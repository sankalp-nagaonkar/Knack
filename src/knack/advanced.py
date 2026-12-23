"""Local model recipes. Share splits and evidence with the small text models.

Only the process owner can point at a trusted base. No task, filename or client argument
selects code, a Hub ID or an arbitrary model directory.
"""

import hashlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

from . import hf_models, learning, recipes
from .errors import KnackError
from .files import Workspace
from .sources import encode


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
    if engine in recipes.ENGINES and len(rows) > recipes.recipe(engine).max_rows:
        raise KnackError(
            f"Use at most {recipes.recipe(engine).max_rows:,} rows per {engine} batch."
        )
    if recipes.modality(engine) == "text":
        return Batch(rows)
    _offline()
    try:
        from .vision_engine import _decode
    except ImportError:
        raise KnackError("Start Knack with the optional vision extra.") from None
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


def bind(spec: recipes.Recipe, config: dict, *, new: bool = False) -> recipes.Runtime:
    """Pin the actual base and recipe. Never rebind old artifacts to a different base."""
    _offline()
    base = None
    if new:
        config.update(recipe=spec.key, recipe_revision=spec.revision)
    else:
        spec.check_config(config)
    if spec.base:
        base, current = hf_models.checkpoint(spec.base)
        if new:
            config["base_sha256"] = current
        elif current != config.get("base_sha256"):
            raise KnackError(
                "The model base changed. Choose the exact checkpoint used for training."
            )
    return spec.runner(config, base)


def _predict(runtime, config, files, batch, texts):
    items = [batch.images[text] for text in texts] if batch.images else texts
    answers = runtime.predict(files, items)
    if len(answers) != len(items) or any(
        d["label"] not in config["labels"]
        or type(d["review"]) is not bool
        or not math.isfinite(d["score"])
        or not 0 <= d["score"] <= 1
        for d in answers
    ):
        raise KnackError("The recipe returned invalid decisions.")
    return answers


def decide(
    engine: str, files: recipes.Artifacts | None, config: dict, batch: Batch, texts: list[str]
) -> list[dict]:
    spec = recipes.recipe(engine)
    if files is None and not spec.compare_base:
        raise KnackError("This recipe cannot score a frozen base.")
    try:
        return _predict(bind(spec, config), config, files, batch, texts)
    except ImportError:
        raise KnackError(f"Start Knack with the optional {engine} runtime.") from None
    except KnackError:
        raise
    except Exception:
        raise KnackError(
            "Could not run the saved recipe. Check the install and checkpoint."
        ) from None


def _regression(before, after, stage):
    if after["macro_f1"] < before["macro_f1"]:
        return f"The update reduced macro F1 on {stage} examples."
    if any(after["per_label"][k]["correct"] < v["correct"] for k, v in before["per_label"].items()):
        return f"The update got fewer examples right in a category on {stage} examples."
    if after["auto_errors"] > before["auto_errors"]:
        return f"The update made more errors without review on {stage} examples."
    if after["auto_sorted"] - after["auto_errors"] < before["auto_sorted"] - before["auto_errors"]:
        return f"The update sorted fewer {stage} examples correctly without review."
    return None


def aggregate(scores: dict) -> dict:
    return {
        k: scores[k] for k in ("accuracy", "macro_f1", "auto_sorted", "auto_errors", "review_rate")
    }


def _fit_candidate(
    spec: recipes.Recipe,
    runtime: recipes.Runtime,
    samples: list[tuple[recipes.Item, str]],
    epochs: int,
    parent: recipes.Artifacts | None,
    report: dict,
) -> recipes.Artifacts:
    start = perf_counter()
    files, stats = runtime.fit(samples, epochs, parent)
    if set(files) != set(spec.files) or not all(isinstance(b, bytes) and b for b in files.values()):
        raise KnackError("The recipe did not return the complete set of model files.")
    if parent and not any(files[k] != parent[k] for k in spec.files if k.endswith(".safetensors")):
        raise KnackError("No weights changed. Keep the parent and check the new examples.")
    report["candidates"].append(
        {
            "name": spec.key,
            "backend": spec.key,
            "training": stats,
            "fit_ms": (perf_counter() - start) * 1000,
            "size_bytes": sum(map(len, files.values())),
        }
    )
    return files


def _improved(before: dict, after: dict) -> bool:
    # _regression has already ruled out trading one category or auto error for another.
    return (
        after["macro_f1"] > before["macro_f1"]
        or after["auto_errors"] < before["auto_errors"]
        or after["auto_sorted"] - after["auto_errors"]
        > before["auto_sorted"] - before["auto_errors"]
    )


def _climb(
    spec: recipes.Recipe,
    config: dict,
    samples: list[tuple[recipes.Item, str]],
    epochs: int,
    parent: recipes.Artifacts | None,
    report: dict,
    validate: Callable[[recipes.Artifacts], dict],
) -> recipes.Artifacts | None:
    """No holdout access. Continue only the best non-regressing serialized state."""
    best = report["parent"]["validation"]
    search = report["search"] = {"trials": [], "best_step": 0, "stop": "budget"}
    if parent is None and learning._qualifies(best, report["min_f1"]):
        search["stop"] = "frozen_passed"
        config["frozen"] = True
        report["comparison"]["validation"] = {"before": aggregate(best), "after": aggregate(best)}
        return {}

    incumbent = parent
    stale = 0
    # An explicit fine_tune request is one update of the exact approved parent.
    rates = spec.learning_rates if parent is None else spec.learning_rates[:1]
    for step, rate in enumerate(rates, 1):
        runtime = bind(spec, {**config, "learning_rate": rate})
        files = _fit_candidate(spec, runtime, samples, epochs, incumbent, report)
        score = validate(files)
        record = report["candidates"][-1]
        record["validation"] = score
        regression = _regression(best, score, "validation")
        accepted = not regression and _improved(best, score)
        search["trials"].append(
            {
                "step": step,
                "learning_rate": rate,
                "device": record["training"].get("device"),
                "accepted": accepted,
                "validation": aggregate(score),
            }
        )
        if accepted:
            incumbent, best, stale = files, score, 0
            search["best_step"] = step
            if learning._qualifies(best, report["min_f1"]):
                search["stop"] = "target"
                break
        else:
            stale += 1
            record["reason"] = regression or "No improvement on validation examples."
            if stale >= 2:
                search["stop"] = "plateau"
                break
    report["comparison"]["validation"] = {
        "before": aggregate(report["parent"]["validation"]),
        "after": aggregate(best),
    }
    if not search["best_step"] or not learning._qualifies(best, report["min_f1"]):
        report["reason"] = (
            "No LoRA step both improved validation without regression and met the target."
        )
        return None
    config["frozen"] = False
    return incumbent


def fit_partitions(
    spec: recipes.Recipe,
    config: dict,
    batch: Batch,
    data: list[tuple[str, str]],
    validation: list[tuple[str, str]],
    holdout: list[tuple[str, str]],
    *,
    min_f1: float,
    epochs: int,
    duplicates: int,
    parent: recipes.Artifacts | None = None,
) -> tuple[recipes.Artifacts | None, dict]:
    """The runtime never receives holdout labels, chooses a winner or publishes files."""
    if parent is not None and spec.update_epochs is None:
        raise KnackError("This recipe cannot continue a saved model.")
    labels = config["labels"]
    comparison = parent is not None or spec.compare_base
    if not 2 <= len(labels) <= spec.max_classes:
        raise KnackError(f"Use 2 to {spec.max_classes} categories for this recipe.")
    # The split is determined by normalized identity. Give the pretrained tokenizer
    # the first original string per identity, including punctuation, case and accents.
    if spec.modality == "text":
        originals = {}
        for message, label in batch.rows:
            if label is not None:
                originals.setdefault(learning.normalized_key(message), message)

        def restore(rows):
            return [(originals[learning.normalized_key(text)], label) for text, label in rows]

        data, validation, holdout = map(restore, (data, validation, holdout))

    report = {
        "selected": None,
        "tested": None,
        "min_f1": min_f1,
        "duplicates": duplicates,
        "split_sha256": {
            stage: hashlib.sha256(encode(rows)).hexdigest()
            for stage, rows in (("train", data), ("validation", validation), ("holdout", holdout))
        },
        "split": {"train": len(data), "validation": len(validation), "test": len(holdout)},
        "test": None,
        "candidates": [],
    }
    try:

        def evaluate(runtime, weights, rows):
            start = perf_counter()
            results = _predict(runtime, config, weights, batch, [text for text, _ in rows])
            return learning.metrics(labels, rows, results, perf_counter() - start)

        runtime = bind(spec, config, new=parent is None)
        if comparison:
            report["parent"] = {"validation": evaluate(runtime, parent, validation)}
            report["reference"] = "parent" if parent is not None else "frozen_base"
            report["comparison"] = {}

        samples = [(batch.images[x], label) for x, label in data] if batch.images else data
        if spec.learning_rates:
            files = _climb(
                spec,
                config,
                samples,
                epochs,
                parent,
                report,
                lambda candidate: evaluate(bind(spec, config), candidate, validation),
            )
            if files is None:
                return None, report
        else:
            files = _fit_candidate(spec, runtime, samples, epochs, parent, report)

        # Reconstruct from the serialized artifact, not the trainer's in-memory state.
        runtime = bind(spec, config)
        for stage, rows in (("validation", validation), ("holdout", holdout)):
            if stage == "validation" and spec.learning_rates:
                continue  # Already checked by _climb.
            if comparison and stage == "holdout":
                report["parent"][stage] = evaluate(runtime, parent, rows)
            after = evaluate(runtime, files, rows) if files else report["parent"][stage]
            if comparison:
                before = report["parent"][stage]
                report["comparison"][stage] = {
                    "before": aggregate(before),
                    "after": aggregate(after),
                }
            if stage == "validation":
                report["candidates"][-1]["validation"] = after
            else:
                report.update(tested=spec.key, test=after)
            if not learning._qualifies(after, min_f1):
                return None, report
            if comparison and (reason := _regression(before, after, stage)):
                report["reason"] = reason
                return None, report
        report["selected"] = spec.key
        return files, report
    except ImportError:
        raise KnackError(f"Start Knack with the optional {spec.key} runtime.") from None
    except KnackError:
        raise
    except Exception:
        raise KnackError(
            "Local training failed. Check the recipe, examples and available memory."
        ) from None


def train(
    engine: str, batch: Batch, task: str, min_f1: float, epochs: int
) -> tuple[recipes.Artifacts | None, dict, dict]:
    recipes.validate_training(engine, epochs)
    spec = recipes.recipe(engine)
    examples = [(x, y) for x, y in batch.rows if y is not None]
    grouped, duplicates = learning._prepare(examples)
    config = {"labels": sorted(grouped), "task": task}
    files, report = fit_partitions(
        spec,
        config,
        batch,
        *learning._split(grouped),
        min_f1=min_f1,
        epochs=epochs,
        duplicates=duplicates,
    )
    return files, config, report
