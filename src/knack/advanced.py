"""Opt-in CPU recipes. Share splits and evidence with the small text models.

Only the process owner can point at a trusted base. No task, filename or client argument
selects code, a Hub ID or an arbitrary model directory.
"""

import hashlib
import math
import os
from dataclasses import dataclass, field
from time import perf_counter

from . import hf_models, learning
from .errors import KnackError
from .files import Workspace

ENGINES = {"system1", "vision"}


def _offline() -> None:
    # Do this before importing any optional packages. These processes only use local bases.
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false"
    )


@dataclass
class Batch:
    rows: list[tuple[str, str | None]]
    images: dict[str, bytes] = field(default_factory=dict)


def inputs(
    ws: Workspace, engine: str, rows: list[tuple[str, str | None]], *, labeled_only: bool = False
) -> Batch:
    if engine == "system1" and len(rows) > 2000:
        raise KnackError("Use at most 2,000 rows per local System 1 batch.")
    if engine != "vision":
        return Batch(rows)
    _offline()
    try:
        from .vision_engine import _decode
    except ImportError:
        raise KnackError("Start Knack with the optional vision extra.") from None
    if len(rows) > 100:
        raise KnackError("The CPU vision pilot accepts at most 100 images per batch.")
    batch = Batch([])
    size = 0
    for name, label in rows:
        if labeled_only and label is None:
            batch.rows.append((name, None))
            continue
        raw = ws.read_image(name)
        size += len(raw)
        if size > 64 * 1024 * 1024:
            raise KnackError("Split the images into batches smaller than 64 MiB.")
        # Hash decoded pixels, not filenames or compressed bytes. A renamed or
        # re-encoded lossless copy must stay in the same partition.
        with _decode(raw) as image:
            digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
            digest.update(image.tobytes())
        key = digest.hexdigest()
        batch.rows.append((key, label))
        batch.images[key] = raw
    return batch


def vision_base(fingerprint: str | None):
    base, current = hf_models.checkpoint("smolvlm")
    if fingerprint is not None and current != fingerprint:
        raise KnackError("The SmolVLM base changed. Choose the exact checkpoint used for training.")
    return base, current


def _vision(task: str, labels: list[str], fingerprint: str | None = None, adapter=None):
    base, current = vision_base(fingerprint)
    from .vision_engine import VisionModel

    return VisionModel(base, task, labels, adapter), current


def _decide(
    engine: str, files: dict[str, bytes], config: dict, batch: Batch, texts: list[str], vision=None
) -> list[dict]:
    if engine == "system1":
        from .laya_engine import predict_batch

        return predict_batch(files, config["labels"], texts)
    if vision is None:
        vision, _ = _vision(config["task"], config["labels"], config["base_sha256"], files)
    answers = []
    for key in texts:
        decision = vision.predict(batch.images[key])
        if not math.isfinite(decision["score"]) or not 0 <= decision["score"] <= 1:
            raise KnackError("The vision model returned an invalid score.")
        answers.append({**decision, "review": decision["score"] < 0.70})
    return answers


def decide(
    engine: str, files: dict[str, bytes], config: dict, batch: Batch, texts: list[str]
) -> list[dict]:
    _offline()
    if engine not in ENGINES:
        raise KnackError("Unsupported recipe. Use a trusted Knack export.")
    try:
        return _decide(engine, files, config, batch, texts)
    except ImportError:
        raise KnackError(f"Start Knack with the optional {engine} extra.") from None
    except KnackError:
        raise
    except Exception:
        raise KnackError(
            "Could not run the saved recipe. Check the install and checkpoint."
        ) from None


def train(
    engine: str, batch: Batch, task: str, min_f1: float, epochs: int
) -> tuple[dict[str, bytes] | None, dict, dict]:
    """Fit once, reload the actual bytes, validate and only then evaluate a holdout."""
    _offline()
    if engine not in ENGINES or (engine == "vision" and not 1 <= epochs <= 10):
        raise KnackError("Choose a supported local recipe and 1 to 10 vision epochs.")
    examples = [(text, label) for text, label in batch.rows if label is not None]
    grouped, duplicates = learning._prepare(examples)
    labels = sorted(grouped)
    data, validation, holdout = learning._split(grouped)
    config = {"labels": labels, "task": task}
    report = {
        "selected": None,
        "tested": None,
        "min_f1": min_f1,
        "duplicates": duplicates,
        "split": {"train": len(data), "validation": len(validation), "test": len(holdout)},
        "test": None,
        "candidates": [],
    }
    start = perf_counter()
    try:
        vision = None
        if engine == "system1":
            from .laya_engine import train as train_laya

            files, training = train_laya(data, labels)
        else:
            vision, config["base_sha256"] = _vision(task, labels)
            training = vision.fit([(batch.images[key], label) for key, label in data], epochs)
            files = vision.export()
            del vision
            vision, _ = _vision(task, labels, config["base_sha256"], files)
        fit_ms = (perf_counter() - start) * 1000

        def evaluate(rows):
            start = perf_counter()
            results = _decide(engine, files, config, batch, [text for text, _ in rows], vision)
            return learning.metrics(labels, rows, results, perf_counter() - start)

        val = evaluate(validation)
        report["candidates"].append(
            {
                "name": engine,
                "backend": engine,
                "training": training,
                "fit_ms": fit_ms,
                "size_bytes": sum(map(len, files.values())),
                "validation": val,
            }
        )
        if not learning._qualifies(val, min_f1):
            return None, config, report
        report["tested"] = engine
        test = report["test"] = evaluate(holdout)
        if not learning._qualifies(test, min_f1):
            return None, config, report
        report["selected"] = engine
        return files, config, report
    except ImportError:
        raise KnackError(f"Start Knack with the optional {engine} extra.") from None
    except KnackError:
        raise
    except Exception:
        raise KnackError(
            "Local training failed. Check the recipe, examples and available memory."
        ) from None
