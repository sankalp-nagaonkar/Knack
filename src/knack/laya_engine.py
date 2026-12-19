"""Optional local CPU engine for one fixed Laya text-classification task."""

import json
import math
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .errors import KnackError
from .learning import normalized_key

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


def _labels(labels: list[str]) -> list[str]:
    if (
        not isinstance(labels, list)
        or not 2 <= len(labels) <= 6
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise KnackError("Provide 2 to 6 distinct nonblank category labels for Laya.")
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
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
            timeout=600,
            input=json.dumps(payload).encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        message = (
            _INVALID
            if action == "predict"
            else "Laya training failed. Check the optional runtime and training examples."
        )
        raise KnackError(message) from None


def train(examples: list[tuple[str, str]], labels: list[str]) -> tuple[dict[str, bytes], dict]:
    """Train on the supplied partition only; return checkpoint files and aggregate stats."""
    labels = _labels(labels)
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
        state = normalized_key(text)
        if not state:
            raise KnackError(invalid)
        rows.append((state, label))
    if {label for _, label in rows} != set(labels):
        raise KnackError("Provide training examples for every Laya category.")
    with TemporaryDirectory(prefix="knack-laya-") as directory:
        root = Path(directory).resolve()
        stats = _worker("train", root, {"rows": rows, "labels": labels})
        return {name: (root / name).read_bytes() for name in _FILES}, stats


def predict_batch(files: dict[str, bytes], labels: list[str], messages: list[str]) -> list[dict]:
    """Score normalized messages in order with a newly loaded local Agent."""
    labels = _labels(labels)
    if (
        not isinstance(files, dict)
        or set(files) != set(_FILES)
        or any(not isinstance(data, bytes) for data in files.values())
    ):
        raise KnackError(_INVALID)
    if not isinstance(messages, list) or any(not isinstance(text, str) for text in messages):
        raise KnackError("Provide a list of messages as text for Laya.")
    with TemporaryDirectory(prefix="knack-laya-") as directory:
        root = Path(directory).resolve()
        for name in _FILES:
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(files[name])
        return _worker(
            "predict",
            root,
            {"states": [normalized_key(text) for text in messages], "labels": labels},
        )


def _fit(root: Path, rows: list[tuple[str, str]], labels: list[str]) -> dict:
    import torch
    from laya.common import DecisionModel, build_head
    from laya.train import TrainConfig, items_from_rows, save_checkpoint, to_internal, train_model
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
    encoder_config = _ENCODER | {"vocab_size": len(tok)}
    encoder = BertModel(BertConfig(**encoder_config))
    model = DecisionModel(encoder, head_layers=1, n_act=1)
    questions = _question(labels)
    target_keys = {label: key for key, label in keys.items()}
    train_rows = (
        {"state": text, "questions": questions, "expected": {"intent": target_keys[label]}}
        for text, label in rows
    )
    items, skipped = items_from_rows(tok, train_rows, _MAX_LEN, _HEAD_MAX_LEN)
    if skipped or len(items) != len(rows):
        raise ValueError("Rejected training items")
    recipe = TrainConfig(
        epochs=_EPOCHS,
        micro_batch=16,
        grad_accum=1,
        encoder_lr=0.003,
        head_lr=0.003,
        loss="soft-ce",
        seed=_SEED,
        log_every=0,
    )
    losses = train_model(model, tok, items, recipe, torch.device("cpu"), _MAX_LEN, _HEAD_MAX_LEN)
    save_checkpoint(model, tok, _agent_config(labels), str(root))
    # Retain only the fixed local loader settings, not dependency-specific extras.
    (root / "encoder/config.json").write_text(json.dumps(encoder_config), encoding="utf-8")
    (root / "tokenizer/tokenizer_config.json").write_text(json.dumps(_TOKENIZER), encoding="utf-8")
    _, _, head_stats = build_head(tok, to_internal("intent", questions["intent"]), _HEAD_MAX_LEN)
    return {
        "seed": _SEED,
        "epochs": _EPOCHS,
        "train_rows": len(rows),
        "vocab_size": len(tok),
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "options_distinct": head_stats["options_distinct"],
        "loss_by_epoch": losses,
        "elapsed_seconds": round(perf_counter() - started, 3),
    }


def _read_config(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def _check_config(actual: dict, expected: dict) -> None:
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Unexpected checkpoint configuration")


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

    # Parse and constrain configuration before Agent/Transformers can use it to locate
    # resources or choose model classes. All paths and the only weight file are fixed.
    _check_config(_read_config(root, "rl_agent_config.json"), _agent_config(labels))
    _check_config(_read_config(root, "tokenizer/tokenizer_config.json"), _TOKENIZER)
    encoder = _read_config(root, "encoder/config.json")
    size = encoder.get("vocab_size")
    if type(size) is not int or size < len(_SPECIAL):
        raise ValueError("Invalid vocabulary size")
    _check_config(encoder, _ENCODER | {"vocab_size": size})
    vocab = _read_config(root, "tokenizer/tokenizer.json")["model"]["vocab"]
    if len(vocab) != size or any(vocab.get(token) != i for i, token in enumerate(_SPECIAL)):
        raise ValueError("Incompatible tokenizer vocabulary")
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
        operation = {"train": _fit, "predict": _score}[action]
        output = operation(Path(directory), **payload)
    print(json.dumps(output, allow_nan=False))
