"""Optional local CPU engine for one fixed Laya text-classification task."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from .errors import KnackError
from .learning import normalized_key

if TYPE_CHECKING:
    from laya.common import DecisionModel
    from torch import Tensor
    from transformers import BertTokenizer

_SEED = 24
_EPOCHS = 20
_MAX_LEN = 64
_HEAD_MAX_LEN = 36
_DEMO = {"Delivery": "card arrival", "PIN": "change pin", "Refund": "request refund"}
_SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
_ENCODER = {
    "model_type": "bert",
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "max_position_embeddings": _MAX_LEN,
    "pad_token_id": 0,
}
_TOKENIZER = {
    "backend": "tokenizers",
    "tokenizer_class": "BertTokenizer",
    "pad_token": "[PAD]",
    "unk_token": "[UNK]",
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
    "mask_token": "[MASK]",
    "do_lower_case": True,
}
_FILES = (
    "rl_agent_config.json",
    "model.safetensors",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)
_INVALID = "Invalid or incompatible Laya checkpoint. Train a fresh model with these labels."
_NO_WORDS = "Each Laya fine-tuning example needs a usable word near the start of its text."
_TUNE_FAILED = (
    "Laya fine-tuning failed to produce usable updated weights. Check the training examples."
)


def _labels(labels: list[str]) -> list[str]:
    if (
        not isinstance(labels, list)
        or not 2 <= len(labels) <= 6
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise KnackError("Provide 2 to 6 distinct nonblank category labels for Laya.")
    try:
        for label in labels:
            label.encode("utf-8")
    except UnicodeEncodeError:
        raise KnackError("Use valid Unicode text for Laya category labels.") from None
    return sorted(labels)


def _options(labels: list[str]) -> dict[str, str]:
    # Fixed structural keys give custom options a distinct token even when every
    # word in their human labels is missing from the train vocabulary.
    if set(labels) == set(_DEMO):
        return {label: label for label in _DEMO}
    return {f"knackoption{i}": label for i, label in enumerate(labels)}


def _question(labels: list[str]) -> dict:
    options = _options(labels)
    descriptions = _DEMO if set(labels) == set(_DEMO) else options
    return {
        "intent": {
            "type": "choice",
            "instructions": "Classify the message",
            "criteria": descriptions,
        }
    }


def _agent_config(labels: list[str]) -> dict:
    return {
        "encoder": "bert",
        "head_layers": 1,
        "act_costs": {},
        "max_len": _MAX_LEN,
        "head_max_len": _HEAD_MAX_LEN,
        "knack_task": {"version": 1, "questions": _question(labels)},
    }


def _worker(action: str, root: Path, payload: dict) -> dict | list:
    if find_spec("laya") is None or not Path(__file__).is_file():
        raise KnackError("Laya is unavailable. Use an environment with the optional Laya runtime.")
    # Laya's trainer unconditionally prints and calls torch.manual_seed. A short-lived
    # subprocess keeps its output, RNG, and thread settings out of the caller's process.
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "knack.laya_engine", action, str(root)],
            cwd=root,
            env={
                **{k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ},
                "HF_HOME": str(root / "hf"),
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
            timeout=600,
            input=json.dumps(payload).encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        output = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        messages = {
            "predict": _INVALID,
            "tune": _TUNE_FAILED,
            "train": "Laya training failed. Check the optional runtime and training examples.",
        }
        raise KnackError(messages[action]) from None
    if isinstance(output, dict) and "error" in output:
        raise KnackError(output["error"])
    return output


def _training_rows(examples: list[tuple[str, str]], labels: list[str]) -> list[tuple[str, str]]:
    if not isinstance(examples, list):
        raise KnackError("Provide a list of Laya training examples.")
    invalid = "Each Laya example needs nonblank text and a declared category."
    rows = []
    for row in examples:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise KnackError(invalid)
        text, label = row
        if not isinstance(text, str) or not isinstance(label, str) or label not in labels:
            raise KnackError(invalid)
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise KnackError("Use valid Unicode text for Laya examples.") from None
        state = normalized_key(text)
        if not state:
            raise KnackError(invalid)
        rows.append((state, label))
    return rows


def train(examples: list[tuple[str, str]], labels: list[str]) -> tuple[dict[str, bytes], dict]:
    """Train on the supplied partition only; return checkpoint files and aggregate stats."""
    labels = _labels(labels)
    rows = _training_rows(examples, labels)
    if {label for _, label in rows} != set(labels):
        raise KnackError("Provide training examples for every Laya category.")
    with TemporaryDirectory(prefix="knack-laya-") as directory:
        root = Path(directory).resolve()
        stats = _worker("train", root, {"rows": rows, "labels": labels})
        return _read_files(root), stats


def _read_files(root: Path) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in _FILES}


def _check_files(files: dict[str, bytes]) -> None:
    if (
        not isinstance(files, dict)
        or set(files) != set(_FILES)
        or any(not isinstance(data, bytes) for data in files.values())
    ):
        raise KnackError(_INVALID)


def _stage_files(root: Path, files: dict[str, bytes]) -> None:
    for name in _FILES:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(files[name])


def fine_tune(
    files: dict[str, bytes], labels: list[str], examples: list[tuple[str, str]], *, epochs: int = 4
) -> tuple[dict[str, bytes], dict]:
    """Continue fitting a local checkpoint on supplied labels only; never modify the input files."""
    labels = _labels(labels)
    _check_files(files)
    if type(epochs) is not int or not 1 <= epochs <= 10:
        raise KnackError("Choose 1 to 10 whole epochs for Laya fine-tuning.")
    if not isinstance(examples, list) or not 1 <= len(examples) <= 2000:
        raise KnackError("Provide 1 to 2000 labeled examples for Laya fine-tuning.")
    rows = _training_rows(examples, labels)
    if any(not any(char.isalnum() for char in text) for text, _ in rows):
        raise KnackError(_NO_WORDS)
    with TemporaryDirectory(prefix="knack-laya-") as directory:
        root = Path(directory).resolve()
        _stage_files(root, files)
        stats = _worker("tune", root, {"rows": rows, "labels": labels, "epochs": epochs})
        return _read_files(root / "tuned"), stats


def predict_batch(files: dict[str, bytes], labels: list[str], messages: list[str]) -> list[dict]:
    """Score normalized messages in order with a newly loaded local Agent."""
    labels = _labels(labels)
    _check_files(files)
    if not isinstance(messages, list) or any(not isinstance(text, str) for text in messages):
        raise KnackError("Provide a list of messages as text for Laya.")
    with TemporaryDirectory(prefix="knack-laya-") as directory:
        root = Path(directory).resolve()
        _stage_files(root, files)
        return _worker(
            "predict",
            root,
            {"states": [normalized_key(text) for text in messages], "labels": labels},
        )


def _fit(root: Path, rows: list[tuple[str, str]], labels: list[str]) -> dict:
    import torch
    from laya.common import DecisionModel
    from tokenizers.pre_tokenizers import BertPreTokenizer
    from transformers import BertConfig, BertModel, BertTokenizer

    started = perf_counter()
    torch.manual_seed(_SEED)
    pre_tokenizer = BertPreTokenizer()
    keys = _options(labels)
    anchors = [] if set(labels) == set(_DEMO) else list(keys)
    words = {word for text, _ in rows for word, _ in pre_tokenizer.pre_tokenize_str(text)}
    tokens = [*_SPECIAL, *anchors, *sorted(words.difference(anchors))]
    tok = BertTokenizer(vocab={word: i for i, word in enumerate(tokens)})
    encoder = BertModel(BertConfig(**_ENCODER, vocab_size=len(tok)))
    model = DecisionModel(encoder, head_layers=1, n_act=1)
    return _optimize(root, model, tok, rows, labels, _EPOCHS, started)


def _optimize(
    root: Path,
    model: DecisionModel,
    tok: BertTokenizer,
    rows: list[tuple[str, str]],
    labels: list[str],
    epochs: int,
    started: float,
    *,
    resume: bool = False,
) -> dict:
    import torch
    from laya.common import build_head, state_room
    from laya.train import TrainConfig, items_from_rows, save_checkpoint, to_internal, train_model

    keys = _options(labels)
    questions = _question(labels)
    target_keys = {label: key for key, label in keys.items()}
    train_rows = (
        {"state": text, "questions": questions, "expected": {"intent": target_keys[label]}}
        for text, label in rows
    )
    items, skipped = items_from_rows(tok, train_rows, _MAX_LEN, _HEAD_MAX_LEN)
    if skipped or len(items) != len(rows):
        raise ValueError("Rejected training items")
    question = to_internal("intent", questions["intent"])
    if resume:
        room = state_room(tok, question, _MAX_LEN, _HEAD_MAX_LEN)
        words = {
            i
            for word, i in tok.get_vocab().items()
            if word not in _SPECIAL and word not in keys and any(c.isalnum() for c in word)
        }
        if any(words.isdisjoint(item["state_ids"][:room]) for item in items):
            raise KnackError(_NO_WORDS)
    recipe = TrainConfig(
        epochs=epochs,
        micro_batch=16,
        grad_accum=1,
        encoder_lr=0.001 if resume else 0.003,
        head_lr=0.001 if resume else 0.003,
        loss="soft-ce",
        seed=_SEED,
        log_every=0,
    )
    losses = train_model(model, tok, items, recipe, torch.device("cpu"), _MAX_LEN, _HEAD_MAX_LEN)
    save_checkpoint(model, tok, _agent_config(labels), str(root))
    # Retain only the fixed local loader settings, not dependency-specific extras.
    encoder_config = _ENCODER | {"vocab_size": len(tok)}
    (root / "encoder/config.json").write_text(json.dumps(encoder_config), encoding="utf-8")
    (root / "tokenizer/tokenizer_config.json").write_text(json.dumps(_TOKENIZER), encoding="utf-8")
    _, _, head_stats = build_head(tok, question, _HEAD_MAX_LEN)
    return {
        "seed": _SEED,
        "epochs": epochs,
        "train_rows": len(rows),
        "vocab_size": len(tok),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "options_distinct": head_stats["options_distinct"],
        "loss_by_epoch": losses,
        "elapsed_seconds": round(perf_counter() - started, 3),
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate checkpoint configuration key")
    return result


def _read_config(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _check_config(actual: dict, expected: dict) -> None:
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Unexpected checkpoint configuration")


def _checkpoint_vocab(root: Path, labels: list[str]) -> tuple[dict[str, int], dict]:
    # Paths, classes, architecture and task come from local constants, not a checkpoint.
    _check_config(_read_config(root, "rl_agent_config.json"), _agent_config(labels))
    _check_config(_read_config(root, "tokenizer/tokenizer_config.json"), _TOKENIZER)
    encoder = _read_config(root, "encoder/config.json")
    size = encoder.get("vocab_size")
    if type(size) is not int or size < len(_SPECIAL):
        raise ValueError("Invalid vocabulary size")
    _check_config(encoder, _ENCODER | {"vocab_size": size})
    tokenizer = _read_config(root, "tokenizer/tokenizer.json")
    vocab = tokenizer["model"]["vocab"]
    required = _SPECIAL if set(labels) == set(_DEMO) else [*_SPECIAL, *_options(labels)]
    if (
        not isinstance(vocab, dict)
        or len(vocab) != size
        or any(type(i) is not int for i in vocab.values())
        or set(vocab.values()) != set(range(size))
        or any(vocab.get(token) != i for i, token in enumerate(required))
    ):
        raise ValueError("Incompatible tokenizer vocabulary")
    return vocab, tokenizer


def _load_for_tune(
    root: Path, labels: list[str]
) -> tuple[DecisionModel, BertTokenizer, dict[str, int], dict[str, Tensor]]:
    import torch
    from laya.common import DecisionModel
    from safetensors import SafetensorError, safe_open
    from transformers import BertConfig, BertModel, BertTokenizer

    try:
        vocab, tokenizer = _checkpoint_vocab(root, labels)
        tok = BertTokenizer(vocab=vocab)
        canonical = json.loads(tok.backend_tokenizer.to_str())
        # Laya's option encoding can leave this fixed truncation on the serialized tokenizer.
        if tokenizer.get("truncation") is not None:
            canonical["truncation"] = {
                "direction": "Right",
                "max_length": 48,
                "strategy": "LongestFirst",
                "stride": 0,
            }
        _check_config(tokenizer, canonical)
        model = DecisionModel(
            BertModel(BertConfig(**_ENCODER, vocab_size=len(vocab))), head_layers=1, n_act=1
        )
        expected = model.state_dict()
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as checkpoint:
            if set(checkpoint.keys()) != expected.keys():
                raise ValueError("Unexpected tensor names")
            for name, tensor in expected.items():
                stored = checkpoint.get_slice(name)
                if stored.get_dtype() != "F16" or stored.get_shape() != list(tensor.shape):
                    raise ValueError("Unexpected tensor type or shape")
            weights = {name: checkpoint.get_tensor(name) for name in expected}
        if not all(torch.isfinite(tensor).all() for tensor in weights.values()):
            raise ValueError("Nonfinite checkpoint tensor")
        model.load_state_dict(weights, strict=True)
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        SafetensorError,
        TypeError,
        ValueError,
    ):
        raise KnackError(_INVALID) from None
    return model, tok, vocab, weights


def _resume(root: Path, rows: list[tuple[str, str]], labels: list[str], epochs: int) -> dict:
    import torch
    from safetensors.torch import load_file
    from transformers import BertTokenizer

    started = perf_counter()
    torch.manual_seed(_SEED)
    model, tok, vocab, before = _load_for_tune(root, labels)
    base_size = len(vocab)
    backend = tok.backend_tokenizer
    new_words = {
        word
        for text, _ in rows
        for word, _ in backend.pre_tokenizer.pre_tokenize_str(
            backend.normalizer.normalize_str(text)
        )[:_MAX_LEN]
        if len(word) <= 100 and any(c.isalnum() for c in word)
    }.difference(vocab)
    if new_words:
        # IDs and old embedding rows are preserved at initialization; train_model can update them.
        vocab.update({word: i for i, word in enumerate(sorted(new_words), base_size)})
        tok = BertTokenizer(vocab=vocab)
        model.encoder.resize_token_embeddings(len(vocab), mean_resizing=False)
    output = root / "tuned"
    stats = _optimize(output, model, tok, rows, labels, epochs, started, resume=True)
    after = load_file(output / "model.safetensors")
    if (
        not all(torch.isfinite(tensor).all() for tensor in after.values())
        or not all(math.isfinite(loss) for loss in stats["loss_by_epoch"])
        or not any(
            not torch.equal(tensor, after[name])
            for name, tensor in before.items()
            if name.startswith(("head.", "scorer."))
        )
    ):
        raise KnackError(_TUNE_FAILED)
    return stats | {"vocab_added": len(new_words)}


def _decision(result: dict, options: dict[str, str], tokens: list[int], unknown: set[int]) -> dict:
    answer = result["answers"]["intent"]
    choice, probs = answer["choice"], answer["probabilities"]
    if (
        probs.keys() != options.keys()
        or choice not in options
        or not all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values())
        or not math.isclose(sum(probs.values()), 1.0, abs_tol=0.00031)
    ):
        return {"label": next(iter(options.values())), "score": 0.0, "review": True}
    score = float(probs[choice])
    runner_up = max(p for label, p in probs.items() if label != choice)
    usage = result["usage"]
    review = (
        not tokens
        or 2 * sum(token in unknown for token in tokens) >= len(tokens)
        or score < 0.70
        or score - runner_up < 0.20
        or bool(usage["truncated"])
        or "intent" in usage.get("options", {})
    )
    return {"label": options[choice], "score": score, "review": review}


def _score(root: Path, states: list[str], labels: list[str]) -> list[dict]:
    from laya import Agent
    from laya.common import encode_text

    _checkpoint_vocab(root, labels)
    agent = Agent(str(root), device="cpu", backend="eager")
    if not states:
        return []
    tok = agent.tok
    options = _options(labels)
    unknown = {tok.unk_token_id}
    if set(labels) != set(_DEMO):
        unknown.update(tok.convert_tokens_to_ids(list(options)))
    results = agent.predict_batch(states, _question(labels), batch_size=16)
    return [
        _decision(
            result,
            options,
            encode_text(tok, state.replace(tok.mask_token, " "), add_special_tokens=False)[
                "input_ids"
            ],
            unknown,
        )
        for state, result in zip(states, results, strict=True)
    ]


if __name__ == "__main__":
    from contextlib import redirect_stdout

    action, directory = sys.argv[1:]
    payload = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        import torch

        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        operation = {"train": _fit, "predict": _score, "tune": _resume}[action]
        try:
            output = operation(Path(directory), **payload)
        except KnackError as exc:
            output = {"error": str(exc)}
    print(json.dumps(output, allow_nan=False))
