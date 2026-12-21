"""Compare saved local classifiers on the same fresh, labeled inputs."""

import platform
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

from . import advanced, assessment, learning, workflow
from .errors import KnackError
from .files import Workspace
from .sources import HISTORY, INBOX, RESULTS, check_version, encode, slug, stamp

_REPORT_FORMAT = "knack-benchmark-v1"
_METRICS = ("accuracy", "macro_f1", "review_rate", "auto_errors", "auto_sorted")


@dataclass
class _Saved:
    name: str
    version: str
    recipe: str
    labels: list[str]
    config: dict
    artifacts: dict[str, bytes]
    model_bytes: int
    files_sha256: dict[str, str]
    index_sha256: str


def _reference(ref: str) -> tuple[str, str | None]:
    if not isinstance(ref, str):
        raise KnackError("Use a saved model name or name@VERSION.")
    name, separator, version = ref.partition("@")
    if slug(name) != name:
        raise KnackError("Use the exact saved model name returned by Knack.")
    return name, check_version(version) if separator else None


def _load(ws: Workspace, name: str, version: str | None) -> tuple[_Saved, bytes]:
    try:
        resolved, receipt, config, artifacts = workflow._restore(ws, name, version)
    except (KeyError, TypeError, ValueError, RecursionError):
        raise KnackError("A saved model is damaged. Restore a trusted copy.") from None
    if "index_sha256" not in receipt:
        raise KnackError("This older version lacks an assessment index. Train a new version first.")
    try:
        index = ws.load(workflow._index_path(name, resolved))
    except KnackError:
        raise KnackError("Restore this version's missing or unreadable assessment index.") from None
    index_sha256 = workflow._sha(index)
    if index_sha256 != receipt["index_sha256"]:
        raise KnackError("The assessment index changed. Restore this version's original index.")

    labels = config.get("labels") if isinstance(config, dict) else None
    model_bytes = receipt.get("bytes")
    if (
        not isinstance(labels, list)
        or not 2 <= len(labels) <= 100
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(set(labels)) != len(labels)
        or type(model_bytes) is not int
        or model_bytes <= 0
    ):
        raise KnackError("A saved model is damaged. Restore a trusted copy.")
    recipe = receipt.get("recipe", "text")
    hashes = {"model.json": receipt["sha256"]} if recipe == "text" else receipt["files"]
    return _Saved(
        name, resolved, recipe, labels, config, artifacts, model_bytes, hashes, index_sha256
    ), index


def _fresh_rows(
    labels: list[str], indexes: list[bytes], rows: list[tuple[str, str | None]]
) -> tuple[list[tuple[str, str]], dict]:
    # Match assessment's filtering rules against the union, not individual model partitions.
    seen_keys: set[bytes] = set()
    for index in indexes:
        seen_keys.update(assessment._read_index(index))
    known = set(labels)
    labels_by_key: dict[bytes, str] = {}
    coverage: set[str] = set()
    tests: list[tuple[str, str]] = []
    duplicates = seen = unlabeled = 0
    for row in rows:
        text, label = assessment._row(row)
        if label is None:
            unlabeled += 1
            continue
        if label not in known:
            raise KnackError("Use only categories from the saved models for benchmark labels.")
        key = assessment._key_digest(text)
        prior = labels_by_key.get(key)
        if prior is not None and prior != label:
            raise KnackError("The same normalized input has different benchmark labels. Fix them.")
        labels_by_key[key] = label
        if key in seen_keys:
            seen += 1
        elif prior is not None:
            duplicates += 1
        else:
            tests.append((text, label))
            coverage.add(label)
    if not tests:
        raise KnackError("Provide fresh labeled inputs not used by any compared model.")
    if coverage != known:
        raise KnackError("Provide at least one unseen labeled input for every model category.")
    return tests, {
        "rows": len(rows),
        "tested": len(tests),
        "duplicates": duplicates,
        "seen": seen,
        "unlabeled": unlabeled,
    }


def _measure(
    model: _Saved, batch: advanced.Batch, rows: list[tuple[str, str]], repeats: int
) -> tuple[dict, dict]:
    texts = [text for text, _ in rows]
    samples = []
    for run in range(repeats):
        start = perf_counter_ns()
        decisions = workflow._predict(model.recipe, model.artifacts, model.config, batch, texts)
        samples.append(perf_counter_ns() - start)
        if run == 0:
            quality = learning.metrics(model.labels, rows, decisions, samples[0] / 1e9)
    elapsed_ns = median(samples)
    auto_count = quality["auto_sorted"]
    summary = {
        "name": model.name,
        "version": model.version,
        "recipe": model.recipe,
        "model_bytes": model.model_bytes,
        **{key: quality[key] for key in _METRICS},
        "auto_accuracy": (auto_count - quality["auto_errors"]) / auto_count if auto_count else None,
        "median_batch_ms": elapsed_ns / 1e6,
        "items_per_second": len(rows) * 1e9 / elapsed_ns if elapsed_ns else None,
    }
    evidence = {
        **summary,
        "batch_ns": samples,
        "files_sha256": model.files_sha256,
        "index_sha256": model.index_sha256,
        "per_label": quality["per_label"],
        "mistakes": quality["mistakes"],
    }
    if model.recipe == "vision":
        evidence["base_sha256"] = model.config["base_sha256"]
    return summary, evidence


def compare(
    ws: Workspace,
    source: str,
    models: list[str],
    repeats: int = 1,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    """Benchmark one to five frozen model references and save a private evidence report."""
    if not isinstance(models, list) or not 1 <= len(models) <= 5:
        raise KnackError("Choose one to five saved model references.")
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise KnackError("Choose one to five benchmark repeats.")
    if (
        not isinstance(source, str)
        or not source
        or source in (HISTORY, INBOX)
        or source.startswith("lesson:")
    ):
        raise KnackError("Choose an approved local file with fresh labels for the benchmark.")
    refs = [_reference(ref) for ref in models]
    loaded: dict[tuple[str, str | None], tuple[_Saved, bytes]] = {}
    for ref in refs:
        if ref not in loaded:
            loaded[ref] = _load(ws, *ref)
    saved = [loaded[ref][0] for ref in refs]
    recipes = {model.recipe for model in saved}
    if "vision" in recipes and len(recipes) > 1:
        raise KnackError("Compare only text models together or only vision models together.")
    labels = saved[0].labels
    if any(set(model.labels) != set(labels) for model in saved[1:]):
        raise KnackError("Choose models with the same categories for a benchmark.")
    recipe = next(recipe for recipe in ("vision", "system1", "text") if recipe in recipes)
    data = workflow._data(ws, recipe, source, text_column, label_column, review_scope)
    batch = advanced.inputs(ws, recipe, data.rows, labeled_only=True)
    rows, counts = _fresh_rows(labels, [index for _, index in loaded.values()], batch.rows)
    summaries, evidence = [], []
    for model in saved:
        summary, details = _measure(model, batch, rows, repeats)
        summaries.append(summary)
        evidence.append(details)

    version = stamp()
    path = f"{RESULTS}/benchmark-{version}.json"
    ws.save(
        path,
        encode(
            {
                "format": _REPORT_FORMAT,
                "version": version,
                "spec": {
                    "source": source,
                    "models": [f"{model.name}@{model.version}" for model in saved],
                    "repeats": repeats,
                    "text_column": text_column,
                    "label_column": label_column,
                    "review_scope": review_scope,
                },
                "input_fingerprint": data.fingerprint,
                "scored_rows_sha256": workflow._sha(encode(rows)),
                "provenance": data.provenance,
                "human_reviewed": data.confirmed,
                "decision_versions": data.decision_versions,
                "runtime": {
                    "python": platform.python_version(),
                    "system": platform.system(),
                    "machine": platform.machine(),
                },
                **counts,
                "models": evidence,
            }
        ),
    )
    return {**counts, "repeats": repeats, "models": summaries, "report": path}
