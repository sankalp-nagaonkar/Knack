"""Compare small text classifiers, and release only a holdout-tested winner."""

import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from heapq import nsmallest
from itertools import batched
from time import perf_counter
from typing import Any

from .errors import KnackError
from .predict import _FORMAT, _features, _tokens, predict

_TOLERANCE = 0.02
_BUILTIN_RECIPES = (("builtin-binary", "binary", 256), ("builtin-ngrams", "ngrams", 1024))
_TUIML_RECIPE = ("tuiml-ngrams", "ngrams", 512)
_Example = tuple[str, str]


def normalized_key(text: str) -> str:
    """Use the same definition of distinct text for preview and training."""
    return " ".join(_tokens(text)) or " ".join(
        unicodedata.normalize("NFKC", text).casefold().split()
    )


def _prepare(examples: list[tuple[str, str]]) -> tuple[dict[str, list[str]], int]:
    if not isinstance(examples, list):
        raise KnackError("Provide a list of (text, label) pairs.")
    seen: dict[str, str] = {}
    grouped: dict[str, list[str]] = defaultdict(list)
    duplicates = 0
    for row in examples:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise KnackError("Each example needs a text and a label.")
        text, label = row
        if not isinstance(text, str) or not isinstance(label, str) or not text.strip():
            raise KnackError("Provide a nonblank text and label for each example.")
        label = label.strip()
        if not label:
            raise KnackError("Provide a nonblank label for each example.")
        try:
            label.encode("utf-8")
        except UnicodeEncodeError:
            raise KnackError("Use valid Unicode text for category labels.") from None
        key = normalized_key(text)
        if key in seen:
            if seen[key] != label:
                raise KnackError(
                    "The same normalized text has different labels. Fix the conflicts."
                )
            duplicates += 1
            continue
        seen[key] = label
        grouped[label].append(key)
    if not 2 <= len(grouped) <= 100:
        raise KnackError("Provide examples for 2 to 100 different labels.")
    if any(len(texts) < 10 for texts in grouped.values()):
        raise KnackError("Provide at least 10 unique texts per label after removing duplicates.")
    return grouped, duplicates


def _order(text: str) -> tuple[bytes, str]:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).digest(), text


def _split(grouped: dict[str, list[str]]) -> tuple[list[_Example], list[_Example], list[_Example]]:
    train, validation, test = [], [], []
    for label, texts in sorted(grouped.items()):
        ordered = sorted(texts, key=_order)
        n = len(texts) // 5
        test.extend((text, label) for text in ordered[:n])
        validation.extend((text, label) for text in ordered[n : 2 * n])
        train.extend((text, label) for text in ordered[2 * n :])
    return train, validation, test


def _vocabulary(train: list[tuple[str, str]], mode: str, limit: int) -> list[str]:
    df: Counter[str] = Counter()
    for text, _ in train:
        df.update(_features(text, mode).keys())
    repeated = (term for term, count in df.items() if count > 1)
    return nsmallest(limit, repeated, key=lambda term: (-df[term], term))


def _builtin(
    train: list[tuple[str, str]], labels: list[str], vocab: list[str], mode: str
) -> tuple[list[float], dict[str, list[float]]]:
    docs = Counter(label for _, label in train)
    priors = [math.log(docs[label] / len(train)) for label in labels]
    allowed = set(vocab)
    counts: dict[str, Counter[str]] = {label: Counter() for label in labels}
    for text, label in train:
        counts[label].update({k: v for k, v in _features(text, mode).items() if k in allowed})
    denominators = [counter.total() + len(vocab) for counter in counts.values()]
    return priors, {
        term: [
            math.log((counts[label][term] + 1) / denom)
            for label, denom in zip(labels, denominators, strict=True)
        ]
        for term in vocab
    }


def _load_tuiml() -> tuple[Any, Any]:
    import numpy as np
    from tuiml.algorithms.bayesian import NaiveBayesMultinomialClassifier

    return np, NaiveBayesMultinomialClassifier


def _tuiml(
    train: list[tuple[str, str]],
    labels: list[str],
    vocab: list[str],
    mode: str,
    api: tuple[Any, Any],
) -> tuple[list[float], dict[str, list[float]]]:
    np, classifier = api
    class_ids = {label: i for i, label in enumerate(labels)}
    term_ids = {term: i for i, term in enumerate(vocab)}

    def matrix(rows: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> tuple[Any, Any]:
        features = np.zeros((len(rows), len(vocab)))
        for i, (text, _) in enumerate(rows):
            for term, count in _features(text, mode).items():
                if term in term_ids:
                    features[i, term_ids[term]] = count
        return features, np.array([class_ids[label] for _, label in rows])

    first: dict[str, tuple[str, str]] = {}
    rest = []
    for row in train:
        if row[1] in first:
            rest.append(row)
        else:
            first[row[1]] = row
    # The first batch needs every class; later batches keep dense allocation bounded.
    estimator = classifier(alpha=1.0).fit(*matrix(list(first.values())))
    for rows in batched(rest, 512):
        estimator.partial_fit(*matrix(rows))
    return estimator.class_prior_.tolist(), dict(
        zip(vocab, estimator.feature_log_prob_.T.tolist(), strict=True)
    )


def _evaluate(model: dict, rows: list[tuple[str, str]]) -> dict:
    start = perf_counter()
    decisions = [predict(model, text) for text, _ in rows]
    return metrics(model["labels"], rows, decisions, perf_counter() - start)


def metrics(
    labels: list[str], rows: list[tuple[str, str]], decisions: list[dict], elapsed: float
) -> dict:
    """Compare frozen decisions on a partition with every category represented."""
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    predictions: Counter[str] = Counter()
    reviews: Counter[str] = Counter()
    auto_errors = 0
    for (_, actual), decision in zip(rows, decisions, strict=True):
        guess = decision["label"]
        predictions[guess] += 1
        confusion[actual][guess] += 1
        reviews[actual] += decision["review"]
        auto_errors += not decision["review"] and guess != actual
    per_label = {}
    mistakes = []
    for label in labels:
        counts = confusion[label]
        support = counts.total()
        correct = counts[label]
        predicted = predictions[label]
        per_label[label] = {
            "support": support,
            "predicted": predicted,
            "correct": correct,
            "mistakes": support - correct,
            "reviewed": reviews[label],
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / support,
            "f1": 2 * correct / (support + predicted),
        }
        for guess, count in sorted(counts.items()):
            if guess != label:
                mistakes.append({"actual": label, "predicted": guess, "count": count})
    return {
        "accuracy": sum(item["correct"] for item in per_label.values()) / len(rows),
        "macro_f1": math.fsum(item["f1"] for item in per_label.values()) / len(per_label),
        "review_rate": reviews.total() / len(rows),
        "auto_errors": auto_errors,
        "auto_sorted": len(rows) - reviews.total(),
        "predict_ms": elapsed * 1000,
        "per_label": per_label,
        "mistakes": mistakes,
    }


def _qualifies(metrics: dict, min_f1: float) -> bool:
    return metrics["macro_f1"] >= min_f1 and metrics["review_rate"] < 1.0


def fit(
    examples: list[tuple[str, str]], *, min_f1: float = 0.0, backend: str = "auto"
) -> tuple[dict | None, dict]:
    """Train, compare on validation, then gate one frozen candidate on holdout."""
    if type(min_f1) not in (int, float) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum F1 score between 0 and 1.")
    if backend not in ("auto", "builtin", "tuiml"):
        raise KnackError("Choose the auto, builtin or tuiml training backend.")

    grouped, duplicates = _prepare(examples)
    train, validation, test = _split(grouped)
    labels = sorted(grouped)
    api = None
    if backend != "builtin":
        try:
            api = _load_tuiml()
        except (ImportError, OSError):
            if backend == "tuiml":
                raise KnackError(
                    "TuiML is unavailable. Install the tuiml extra or use builtin."
                ) from None
    recipes = [("builtin", recipe) for recipe in _BUILTIN_RECIPES] if backend != "tuiml" else []
    if api is not None:
        recipes.append(("tuiml", _TUIML_RECIPE))
    report = {
        "selected": None,
        "tested": None,
        "min_f1": min_f1,
        "candidates": [],
        "split": {"train": len(train), "validation": len(validation), "test": len(test)},
        "test": None,
        "duplicates": duplicates,
    }
    eligible = []
    for engine, (name, mode, limit) in recipes:
        start = perf_counter()
        vocab = _vocabulary(train, mode, limit)
        if engine == "tuiml" and api is not None:
            priors, weights = _tuiml(train, labels, vocab, mode, api)
        else:
            priors, weights = _builtin(train, labels, vocab, mode)
        model = {
            "format": _FORMAT,
            "labels": labels,
            "features": mode,
            "bias": [round(n, 10) for n in priors],
            "weights": {term: [round(n, 10) for n in values] for term, values in weights.items()},
        }
        fit_ms = (perf_counter() - start) * 1000
        size = len(
            json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        )
        metrics = _evaluate(model, validation)
        candidate = {
            "name": name,
            "backend": engine,
            "size_bytes": size,
            "fit_ms": fit_ms,
            "validation": metrics,
        }
        report["candidates"].append(candidate)
        if _qualifies(metrics, min_f1):
            eligible.append((size, -metrics["macro_f1"], name, model))

    if not eligible:
        return None, report
    best = -min(entry[1] for entry in eligible)
    _, _, name, winner = min(entry for entry in eligible if -entry[1] >= best - _TOLERANCE)
    report["tested"] = name
    report["test"] = _evaluate(winner, test)
    if not _qualifies(report["test"], min_f1):
        return None, report
    report["selected"] = name
    return winner, report
