"""Run a Knack text classifier with Python's standard library alone.

MIT License

Copyright (c) 2026 Knack contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from itertools import pairwise
from pathlib import Path

if __package__ == "knack":
    from .errors import KnackError
else:

    class KnackError(ValueError):
        """A safe input error when this file is used outside Knack."""


_FORMAT = "knack-text-v1"
_WORD = re.compile(r"[^\W_]+")
_INVALID_MODEL = "Invalid or unsupported model. Export a fresh Knack model and try again."


def _tokens(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _features(text: str, mode: str) -> Counter[str]:
    words = _tokens(text)
    if mode == "binary":
        return Counter(dict.fromkeys(words, 1))
    counts = Counter(words)
    counts.update(f"{a} {b}" for a, b in pairwise(words))
    return counts


def _valid_vector(values: object, n: int) -> bool:
    return (
        isinstance(values, list)
        and len(values) == n
        and all(type(x) in (int, float) and -1e6 <= x <= 1e6 for x in values)
    )


def _model_parts(model: dict) -> tuple[list[str], str, list[float], dict[str, list[float]]]:
    if not isinstance(model, dict) or model.get("format") != _FORMAT:
        raise KnackError(_INVALID_MODEL)
    labels = model.get("labels")
    mode = model.get("features")
    bias = model.get("bias")
    weights = model.get("weights")
    if (
        not isinstance(labels, list)
        or not 2 <= len(labels) <= 100
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(set(labels)) != len(labels)
        or mode not in ("binary", "ngrams")
        or not _valid_vector(bias, len(labels))
        or not isinstance(weights, dict)
    ):
        raise KnackError(_INVALID_MODEL)
    return labels, mode, bias, weights


def predict(model: dict, text: str) -> dict:
    """Return the top label, a model score, and whether a human should review it."""
    if not isinstance(text, str):
        raise KnackError("Provide the message as text.")
    labels, mode, bias, weights = _model_parts(model)
    n = len(labels)
    evidence = [0.0] * n
    # High scores can come from a pile of weak words or class imbalance.
    # Require a distinctive feature and reasonable coverage of the message.
    features = _features(text, mode)
    words = known = 0
    supported = set()
    for feature, count in features.items():
        unigram = " " not in feature
        words += unigram
        if feature not in weights:
            continue
        vector = weights[feature]
        if not _valid_vector(vector, n):
            raise KnackError(_INVALID_MODEL)
        known += unigram
        leader = max(range(n), key=vector.__getitem__)
        alternative = max(value for i, value in enumerate(vector) if i != leader)
        if vector[leader] - alternative >= math.log(5):
            supported.add(leader)
        for i, weight in enumerate(vector):
            evidence[i] += weight * count

    logits = [prior + signal for prior, signal in zip(bias, evidence, strict=True)]
    best = max(range(n), key=logits.__getitem__)
    shifted = [math.exp(logit - logits[best]) for logit in logits]
    total = sum(shifted)
    score = 1.0 / total
    review = best not in supported or 2 * known < words or score < 0.70
    return {"label": labels[best], "score": score, "review": review}


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, metavar="model.json")
    parser.add_argument("text", metavar="message")
    args = parser.parse_args()
    try:
        model = json.loads(args.model.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        parser.error("Could not read the model. Choose a readable Knack JSON export.")
    try:
        result = predict(model, args.text)
    except KnackError as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    _main()
