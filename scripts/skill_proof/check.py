#!/usr/bin/env python3
"""Reproduce the offline HF Sentence Transformers proof; not a shipped Knack backend.

Guided by huggingface/skills train-sentence-transformers, revision a36995947892afcd42e27f168c9d9962f54ff273
(Apache-2.0, see LICENSE-APACHE). Adapted for a train-only tokenizer, three-category
retrieval, CPU-only optimization, no Hub/telemetry, and fresh-process parity checks.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

# Avoid creating bytecode files in the supplied environment.
sys.dont_write_bytecode = True

SAMPLE = Path(__file__).resolve().parents[2] / "src" / "knack" / "samples" / "history.csv"
ROOT = Path.cwd()
SEED = 12
DIM = 32
STEPS = 60
LABELS = {name: i for i, name in enumerate(("Delivery", "PIN", "Refund"))}


def setup_logging(mode):
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        format="%(message)s",
        level=logging.INFO,
        force=True,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(ROOT / "logs" / f"proof-{mode}.log", mode="w"),
        ],
    )
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--step", choices=("smoke", "fit", "reload"), dest="mode", help=argparse.SUPPRESS
    )
    cli = parser.parse_args()
    if cli.mode is None:
        with tempfile.TemporaryDirectory(prefix="knack-embedding-") as out:
            for mode in ("smoke", "fit", "reload"):
                subprocess.run(
                    [sys.executable, "-I", str(Path(__file__).resolve()), "--step", mode],
                    cwd=out,
                    env={
                        "HOME": out,
                        "PATH": os.defpath,
                        "HF_HUB_OFFLINE": "1",
                        "HF_HUB_DISABLE_TELEMETRY": "1",
                        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                        "OMP_NUM_THREADS": "2",
                        "KNACK_PROOF_TMP": out,
                    },
                    timeout=90,
                    check=True,
                )
        return
    if (
        not os.environ.get("KNACK_PROOF_TMP")
        or Path(os.environ["KNACK_PROOF_TMP"]).resolve() != ROOT
    ):
        parser.error("Run the full proof without --step.")
    scratch = ROOT
    tempfile.tempdir = str(scratch)
    signal.alarm(80)  # hard per-process ceiling, including imports and checkpoint/eval I/O
    setup_logging(cli.mode)
    run(cli.mode, scratch)
    signal.alarm(0)


def run(mode, scratch):
    import numpy as np
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerModelCardData,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
        __version__,
    )
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
    from sentence_transformers.sentence_transformer.losses import (
        BatchAllTripletLoss,
        BatchHardTripletLossDistanceFunction,
    )
    from sentence_transformers.sentence_transformer.modules import StaticEmbedding
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.normalizers import NFKC, Lowercase, Sequence
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import set_seed

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    set_seed(SEED)
    logging.info(
        "mode=%s sentence-transformers=%s torch=%s CPU threads=%s interop=%s",
        mode,
        __version__,
        torch.__version__,
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
    )

    normalizer = Sequence([NFKC(), Lowercase()])
    pretokenizer = Whitespace()

    def tokens(text):
        return tuple(
            token for token, _ in pretokenizer.pre_tokenize_str(normalizer.normalize_str(text))
        )

    # Group by tokenized form before splitting and remove conflicting labels entirely.
    # No label strings, frequency counts, or vocabulary entries from holdout enter training.
    grouped = defaultdict(dict)
    with SAMPLE.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["text", "label"]
        for row in reader:
            text = row["text"].strip()
            key = tokens(text)
            assert key and row["label"] in LABELS
            grouped[key].setdefault(row["label"], text)
    by_label = defaultdict(list)
    for entries in grouped.values():
        if len(entries) == 1:
            label, text = next(iter(entries.items()))
            by_label[label].append((text, label))
    rng = random.Random(SEED)
    train, queries, corpus = [], [], []
    for label in LABELS:
        rows = sorted(by_label[label])
        rng.shuffle(rows)
        n = max(2, int(len(rows) * 0.15))
        assert len(rows) - 2 * n >= 24
        queries.extend(rows[:n])
        corpus.extend(rows[n : 2 * n])
        train.extend(rows[2 * n :])
    if mode == "smoke":
        # Smoke uses training-side rows only; reserve small disjoint slices for its checks.
        groups = [[row for row in train if row[1] == label] for label in LABELS]
        train = [row for rows in groups for row in rows[:12]]
        queries = [row for rows in groups for row in rows[12:14]]
        corpus = [row for rows in groups for row in rows[14:18]]
    rng.shuffle(corpus)  # do not give tie ordering a category block structure
    partitions = [{tokens(text) for text, _ in rows} for rows in (train, queries, corpus)]
    assert (
        sum(map(len, partitions))
        == len(set.union(*partitions))
        == len(train) + len(queries) + len(corpus)
    )
    stats = [
        dict(sorted(Counter(label for _, label in rows).items()))
        for rows in (train, queries, corpus)
    ]
    logging.info(
        "train=%s queries=%s corpus=%s token-key overlap=0 ambiguous groups=%d",
        *stats,
        sum(len(x) > 1 for x in grouped.values()),
    )

    vocab = {"[UNK]": 0}
    vocab.update(
        {
            word: i
            for i, word in enumerate(
                sorted({word for text, _ in train for word in tokens(text)}), 1
            )
        }
    )
    for name, rows in (("queries", queries), ("corpus", corpus)):
        terms = [word for text, _ in rows for word in tokens(text)]
        unknown = sum(word not in vocab for word in terms)
        logging.info("%s OOV=%d/%d (%.2f%%)", name, unknown, len(terms), 100 * unknown / len(terms))

    docs = {f"d{i}": text for i, (text, _) in enumerate(corpus)}
    qrels = {
        f"q{i}": {f"d{j}" for j, (_, doc_label) in enumerate(corpus) if doc_label == label}
        for i, (_, label) in enumerate(queries)
    }
    evaluator = InformationRetrievalEvaluator(
        queries={f"q{i}": text for i, (text, _) in enumerate(queries)},
        corpus=docs,
        relevant_docs=qrels,
        name="intent-proxy",
        show_progress_bar=False,
        batch_size=32,
        accuracy_at_k=[1],
        precision_recall_at_k=[10],
        mrr_at_k=[10],
        ndcg_at_k=[10],
        map_at_k=[10],
        write_csv=False,
    )
    steps = 1 if mode == "smoke" else STEPS
    checkpoint = scratch / f"checkpoint-{steps}"
    reference = scratch / "parity.npz"
    eval_texts = [text for text, _ in queries + corpus]

    def evaluate(model, phase):
        metrics = evaluator(model)
        logging.info(
            "%s %s", phase, " ".join(f"{key}={value:.8f}" for key, value in sorted(metrics.items()))
        )
        return metrics

    if mode == "reload":
        assert checkpoint.is_dir() and reference.is_file()
        model = SentenceTransformer(
            str(checkpoint), device="cpu", local_files_only=True, trust_remote_code=False
        )
        assert model[0].tokenizer.get_vocab() == vocab
        embeddings = model.encode(eval_texts, batch_size=32, show_progress_bar=False)
        metrics = evaluate(model, "reload")
        with np.load(reference, allow_pickle=False) as saved:
            assert np.isfinite(embeddings).all()
            assert embeddings.shape == saved["embeddings"].shape
            assert np.array_equal(embeddings, saved["embeddings"])
            assert list(sorted(metrics)) == saved["metric_names"].tolist()
            assert np.array_equal([metrics[key] for key in sorted(metrics)], saved["metric_values"])
        logging.info(
            "fresh process reload parity PASS: %s embeddings, max_abs_diff=0, %d metrics exactly equal",
            embeddings.shape,
            len(metrics),
        )
        return

    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pretokenizer
    static_embedding = StaticEmbedding(tokenizer, embedding_dim=DIM)
    model = SentenceTransformer(
        modules=[static_embedding],
        device="cpu",
        similarity_fn_name="cosine",
        model_card_data=SentenceTransformerModelCardData(
            language="en", model_name="BANKING77 offline proof"
        ),
    )
    weights_before = static_embedding.embedding.weight.detach().clone()
    logging.info("vocab=%d dims=%d parameters=%d", len(vocab), DIM, weights_before.numel())
    train_dataset = Dataset.from_dict(
        {
            "text": [text for text, _ in train],
            "label": [LABELS[label] for _, label in train],
        }
    )
    loss = BatchAllTripletLoss(
        model, distance_metric=BatchHardTripletLossDistanceFunction.cosine_distance, margin=0.2
    )
    baseline = evaluate(model, "baseline")
    metric_key = evaluator.primary_metric
    assert metric_key == "intent-proxy_cosine_ndcg@10"
    baseline_eval = baseline[metric_key]
    args = SentenceTransformerTrainingArguments(
        output_dir=str(scratch),
        max_steps=steps,
        per_device_train_batch_size=24,
        learning_rate=0.05,
        weight_decay=0.0,
        warmup_steps=0,
        lr_scheduler_type="linear",
        use_cpu=True,
        bf16=False,
        fp16=False,
        dataloader_num_workers=0,
        batch_sampler=BatchSamplers.GROUP_BY_LABEL,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=10,
        logging_first_step=True,
        disable_tqdm=True,
        report_to="none",
        push_to_hub=False,
        run_name=f"offline-proof-{mode}",
        seed=SEED,
        data_seed=SEED,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_dataset, loss=loss
    )
    start = time.monotonic()
    result = trainer.train()
    assert (
        result.global_step == steps
        and math.isfinite(result.training_loss)
        and result.training_loss > 0
    )
    weights = static_embedding.embedding.weight.detach()
    assert torch.isfinite(weights).all() and not torch.equal(weights, weights_before)
    logging.info(
        "trainer steps=%d avg_loss=%.8f train_seconds=%.3f max_weight_delta=%.8f",
        result.global_step,
        result.training_loss,
        time.monotonic() - start,
        (weights - weights_before).abs().max().item(),
    )
    post = evaluate(model, "post")
    score = post[metric_key]
    assert math.isfinite(score) and math.isfinite(baseline_eval)
    if mode == "fit":
        model.save_pretrained(str(checkpoint), safe_serialization=True)
        assert (
            checkpoint.is_dir()
            and list(checkpoint.rglob("model.safetensors"))
            and list(checkpoint.rglob("tokenizer.json"))
        )
        embeddings = model.encode(eval_texts, batch_size=32, show_progress_bar=False)
        assert np.isfinite(embeddings).all()
        np.savez(
            reference,
            embeddings=embeddings,
            metric_names=sorted(post),
            metric_values=[post[key] for key in sorted(post)],
        )
        logging.info("saved trainer checkpoint %s (model-only, temporary)", checkpoint.name)
    delta = score - baseline_eval
    verdict = "WIN" if delta >= 0.005 else "MARGINAL" if delta >= 0 else "REGRESSION"
    logging.info(
        "VERDICT: %s | score=%.4f | baseline=%.4f | delta=%+.4f",
        verdict,
        score,
        baseline_eval,
        delta,
    )


if __name__ == "__main__":
    main()
