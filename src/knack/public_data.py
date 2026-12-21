"""Reviewed Hub metadata for offline suggestions. No examples or execution from the catalog."""

import json
import re
from importlib.resources import files

from .errors import KnackError


def catalog() -> dict:
    return json.loads(files("knack").joinpath("public_datasets.json").read_bytes())


def _terms(phrase: str) -> set[str]:
    # Split dataset identifiers as well as prose ("GetDirections", "pending_transfer").
    phrase = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", phrase)
    return {
        w.removesuffix("s") if len(w) > 3 else w for w in re.findall("[a-z0-9]+", phrase.lower())
    }


def _describe(key: str, entry: dict) -> dict:
    return {"key": key, **{k: entry[k] for k in ("id", "revision", "license", "scope")}}


def suggest(query: str) -> list[dict]:
    """Match words, not meaning. Never use this shortlist as a training label selection."""
    words = _terms(query)
    topics = set(re.findall("[a-z0-9_]+", query.casefold()))
    results = []
    for key, entry in catalog().items():
        if key not in topics and not words.intersection(_terms(" ".join(entry["keywords"]))):
            continue
        outside = bool(topics.intersection(entry["unsupported"]))
        hits = []
        if not outside:
            for label in entry["labels"]:
                names = [label, *entry["aliases"].get(label, [])]
                if any(_terms(name) <= words for name in names):
                    hits.append(label)
        results.append(
            {
                **_describe(key, entry),
                "scope_warning": outside,
                "matching_labels": hits,
                "available_labels": entry["labels"],
                "files": entry["files"],
                "text_column": entry["text_column"],
                "label_column": entry["label_column"],
            }
        )
    return sorted(results, key=lambda r: (r["scope_warning"], -len(r["matching_labels"])))


def verify(entry: dict, split: str, meta: dict) -> None:
    """Check published schema/order, terms and file identity before any file request."""
    expected = entry["files"][split]
    columns = {entry["text_column"], entry["label_column"]}
    if (
        meta["id"] != entry["id"]
        or meta["revision"] != entry["revision"]
        or meta["gated"] is not False
        or meta["license"] != entry["license"]
        or not columns.issubset(meta["columns"])
        or meta["class_labels"].get(entry["label_column"]) != entry["labels"]
        or not any(expected.items() <= file.items() for file in meta["files"])
    ):
        raise KnackError(
            "Published details differ from the pinned public dataset. Stop and check the source."
        )


def identify(record: dict, labels: set[str]) -> dict | None:
    """Expose only constants from our catalog, never local aliases or arbitrary Hub metadata."""
    for key, entry in catalog().items():
        if record.get("repo") != entry["id"] or record.get("revision") != entry["revision"]:
            continue
        if (
            any(record.get(k) != entry[k] for k in ("license", "text_column", "label_column"))
            or record.get("class_names") != entry["labels"]
        ):
            return None
        mapping = record.get("label_map")
        if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()):
            return None
        if mapping and set(mapping.values()) != labels:
            return None
        original = set(mapping) if mapping else labels
        if not original or not original.issubset(entry["labels"]):
            return None
        for split, file in entry["files"].items():
            if all(record.get(k) == v for k, v in file.items()):
                return {
                    **_describe(key, entry),
                    "split": split,
                    "usage": "evaluate" if record["usage"] == "evaluate" else "train",
                    "original_labels": [label for label in entry["labels"] if label in original],
                    "renamed": any(k != v for k, v in mapping.items()),
                }
    return None
