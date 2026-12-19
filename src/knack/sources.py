"""Resolve approved inputs, record people’s decisions and keep model guesses separate."""

import csv
import hashlib
import json
import random
import re
import secrets
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files

from .errors import KnackError
from .files import Workspace, csv_bytes
from .learning import normalized_key

HISTORY = "demo:history"
INBOX = "demo:inbox"
RESULTS = "Knack Results"
MIN_PER_LABEL = 10
MAX_LABELS = 100
MAX_LESSON = 5000


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ-") + secrets.token_hex(4)


def check_version(value: str) -> str:
    if not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z-[a-f0-9]{8}", value):
        raise KnackError("Use a version or review ID returned by Knack.")
    return value


def slug(name: str) -> str:
    key = "-".join(name.lower().split())
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", key) or key in {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"{prefix}{i}" for prefix in ("com", "lpt") for i in range(10)),
    }:
        raise KnackError("Choose a short name using English letters, numbers, spaces or hyphens.")
    return key


def encode(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def read_record(ws: Workspace, path: str) -> dict:
    try:
        value = json.loads(ws.load(path))
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (ValueError, RecursionError) as exc:
        raise KnackError("A saved Knack file is damaged. Restore it from a trusted copy.") from exc


def category(value: str) -> str:
    label = value.strip()
    if not label or len(label) > 64 or not label.isprintable() or label[0] in "=+@-":
        raise KnackError("Use short, plain category names. Check the label column you selected.")
    return label


def summary(rows: list[tuple[str, str | None]]) -> dict:
    counts = Counter(category(label) for _, label in rows if label)
    if len(counts) > MAX_LABELS:
        raise KnackError("Found over 100 categories. Check your label column or narrow the task.")
    distinct = Counter(
        label for _, label in {(normalized_key(text), lab) for text, lab in rows if lab}
    )
    missing = {
        label: MIN_PER_LABEL - distinct[label]
        for label in counts
        if distinct[label] < MIN_PER_LABEL
    }
    return {
        "rows": len(rows),
        "unlabeled": len(rows) - counts.total(),
        "labels": dict(sorted(counts.items())),
        "needed_by_label": missing,
        "ready_to_try": len(counts) >= 2 and not missing,
    }


def catalog(ws: Workspace) -> dict:
    sources = ws.discover()
    lessons = [f"lesson:{name}" for name in ws.children(".knack/lessons")]
    return {
        "sources": (sources + lessons)[:100],
        "total": len(sources) + len(lessons),
        "sample": {
            "history": HISTORY,
            "inbox": INBOX,
            "task": "Route card support messages to Delivery, PIN or Refund.",
            "data": "Subset of PolyAI BANKING77 (CC BY 4.0), bundled for offline use.",
        },
        "next": "Preview a file, try the sample, or share real examples with your connected assistant.",
    }


def sample(alias: str) -> list[tuple[str, str | None]]:
    filename = {HISTORY: "history.csv", INBOX: "inbox.csv"}[alias]
    with files("knack").joinpath("samples", filename).open("r", encoding="utf-8", newline="") as f:
        return [(row["text"], row.get("label")) for row in csv.DictReader(f)]


@dataclass
class Data:
    source: str
    rows: list[tuple[str, str | None]]
    fingerprint: str
    confirmed: int
    provenance: str

    def preview(self) -> dict:
        result = summary(self.rows)
        if self.source == INBOX:
            advice = "Sort this illustrative inbox with a saved model. It has no ground truth."
        elif result["ready_to_try"]:
            advice = "Check that the labels are real past decisions, then fit and evaluate."
        elif result["unlabeled"]:
            advice = "Ask your connected assistant for a private review sheet, or provide labeled history."
        else:
            advice = (
                "Collect at least ten distinct real examples for each of two or more categories."
            )
        return {
            "source": self.source,
            "provenance": self.provenance,
            "human_reviewed": self.confirmed,
            **result,
            "next": advice,
        }


def _lesson(ws: Workspace, name: str) -> list[tuple[str, str]]:
    path = f".knack/lessons/{slug(name)}"
    rows = []
    for version in ws.children(path):
        entry = read_record(ws, f"{path}/{check_version(version)}/examples.json")
        rows.extend((item["text"], item["label"]) for item in entry["examples"])
        if len(rows) > MAX_LESSON:
            raise KnackError("For larger collections, use a local file instead.")
    return rows


def add_examples(ws: Workspace, name: str, examples: list[dict[str, str]]) -> dict:
    """Store only examples already provided and labeled by the person in chat."""
    key = slug(name)
    if not 1 <= len(examples) <= 50:
        raise KnackError("Add between 1 and 50 real examples at a time.")
    existing = _lesson(ws, key)
    if len(existing) + len(examples) > MAX_LESSON:
        raise KnackError("For larger collections, use a local file instead.")
    clean = []
    for item in examples:
        text = item["text"].strip()
        if not text or len(text) > 4000 or "\0" in text:
            raise KnackError("Examples should have between 1 and 4,000 characters.")
        clean.append({"text": text, "label": category(item["label"])})
    result = summary(existing + [(item["text"], item["label"]) for item in clean])
    ws.save(f".knack/lessons/{key}/{stamp()}/examples.json", encode({"examples": clean}))
    return {"source": f"lesson:{key}", **result}


def resolve(
    ws: Workspace, source: str, text_column: str | None = None, label_column: str | None = None
) -> Data:
    if source in (HISTORY, INBOX):
        rows = sample(source)
        provenance = (
            "PolyAI BANKING77, CC BY 4.0 (subset)" if source == HISTORY else "Illustrative inputs"
        )
    elif source.startswith("lesson:"):
        rows = _lesson(ws, source.removeprefix("lesson:"))
        provenance = "User-provided examples from chat"
    else:
        rows = ws.read(source, text_column=text_column, label_column=label_column)
        provenance = "Local file; only supplied labels and confirmed decisions count"
    if not rows:
        raise KnackError("No messages yet. Choose another source or add real examples.")
    if any(len(text) > 16384 for text, _ in rows):
        raise KnackError("Use short messages of at most 16,384 characters each.")
    fingerprint = hashlib.sha256(encode([source, rows])).hexdigest()
    if source in (HISTORY, INBOX):
        return Data(source, rows, fingerprint, 0, provenance)
    path = f".knack/labels/{fingerprint}"
    confirmed = set()
    for version in ws.children(path):
        record = read_record(ws, f"{path}/{check_version(version)}/decisions.json")
        for row, label in record["decisions"].items():
            index = int(row) - 1
            if index not in range(len(rows)):
                raise KnackError("A saved decision no longer matches this source.")
            rows[index] = (rows[index][0], category(label))
            confirmed.add(index)
    return Data(source, rows, fingerprint, len(confirmed), provenance)


def prepare_review(
    ws: Workspace,
    source: str,
    categories: list[str],
    count: int = 12,
    text_column: str | None = None,
    label_column: str | None = None,
) -> dict:
    """Choose a mix of uncertain and random items locally. Hints are never labels."""
    if source in (HISTORY, INBOX) or source.startswith("lesson:"):
        raise KnackError("Review sheets are for your own local files. Choose a file to review.")
    if not 1 <= count <= 50:
        raise KnackError("Choose between 1 and 50 items to review.")
    options = list(dict.fromkeys(category(c) for c in categories))
    if not 2 <= len(options) <= MAX_LABELS:
        raise KnackError("Choose between 2 and 100 distinct categories.")
    data = resolve(ws, source, text_column, label_column)
    if not set(summary(data.rows)["labels"]).issubset(options):
        raise KnackError("Include every existing category when requesting a review.")
    pending = [i for i, (_, label) in enumerate(data.rows) if not label]
    pool = pending or list(range(len(data.rows)))
    rng = random.SystemRandom()
    rng.shuffle(pool)
    terms = [set(re.findall(r"\w+", label.casefold())) for label in options]

    def uncertain(i: int) -> bool:
        words = set(re.findall(r"\w+", data.rows[i][0].casefold()))
        return sum(bool(words & group) for group in terms) != 1

    random_count = min(len(pool), (count + 1) // 2)
    chosen = pool[:random_count]
    chosen.extend(
        sorted(pool[random_count:], key=lambda i: not uncertain(i))[: count - random_count]
    )
    review = stamp()
    sheet = f"{RESULTS}/review-{review}.csv"
    ws.save(
        sheet,
        csv_bytes(
            ["row", "message", "current_label"],
            [[str(i + 1), data.rows[i][0], data.rows[i][1] or ""] for i in chosen],
        ),
    )
    ids = [str(i + 1) for i in chosen]
    ws.save(
        f".knack/reviews/{review}.json",
        encode(
            {
                "source": source,
                "text_column": text_column,
                "label_column": label_column,
                "fingerprint": data.fingerprint,
                "rows": ids,
                "categories": options,
            }
        ),
    )
    return {
        "review_id": review,
        "file": sheet,
        "rows": ids,
        "categories": options,
        "next": "Open the local sheet. Reply with row numbers and choices, not message text. Skip uncertain rows.",
    }


def confirm_labels(ws: Workspace, review_id: str, decisions: dict[str, str]) -> dict:
    sheet = read_record(ws, f".knack/reviews/{check_version(review_id)}.json")
    if not decisions or any(
        k not in sheet["rows"] or v not in sheet["categories"] for k, v in decisions.items()
    ):
        raise KnackError("Use row numbers and exact categories from this review sheet.")
    data = resolve(ws, sheet["source"], sheet["text_column"], sheet["label_column"])
    if data.fingerprint != sheet["fingerprint"]:
        raise KnackError("The input changed. Prepare a new sheet so the row numbers match.")
    ws.save(
        f".knack/labels/{data.fingerprint}/{stamp()}/decisions.json",
        encode({"review_id": review_id, "decisions": decisions}),
    )
    updated = resolve(ws, sheet["source"], sheet["text_column"], sheet["label_column"])
    return updated.preview()
