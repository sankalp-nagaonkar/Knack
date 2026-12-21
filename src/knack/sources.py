"""Resolve approved inputs, record people’s decisions and keep model guesses separate."""

import csv
import hashlib
import io
import json
import random
import re
import secrets
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.resources import files

from .errors import KnackError
from .files import Workspace, _table_lines, csv_bytes
from .learning import normalized_key

HISTORY = "demo:history"
INBOX = "demo:inbox"
RESULTS = "Knack Results"
MIN_PER_LABEL = 10
MAX_LABELS = 100
MAX_LESSON = 5000
_REVIEW_COLUMNS = ["row", "message", "current_label", "decision", "review_id"]
_REVIEW_BYTES = 4 * 1024 * 1024  # Fits 50 messages of 16,384 four-byte characters each.


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ-") + secrets.token_hex(4)


def check_version(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z-[a-f0-9]{8}", value):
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
    datasets = [f"dataset:{name}" for name in reversed(ws.children(".knack/datasets"))]
    available = sources + lessons + datasets
    return {
        "sources": available[:100],
        "total": len(available),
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
    decision_versions: dict[str, str] = field(default_factory=dict)
    review_scope: str | None = None
    evaluation_only: bool = False
    public_dataset: dict | None = None

    def preview(self) -> dict:
        result = summary(self.rows)
        if self.evaluation_only:
            result["ready_to_try"] = False
            advice = (
                "Reserved for independent assessment or benchmarking. Do not fit on this split."
            )
        elif self.source == INBOX:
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
            **({"public_dataset": self.public_dataset} if self.public_dataset else {}),
            "human_reviewed": self.confirmed,
            **({"review_scope": self.review_scope} if self.review_scope else {}),
            **result,
            "next": advice
            + (" Reuse this review_scope only for the same decision." if self.review_scope else ""),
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
    ws: Workspace,
    source: str,
    text_column: str | None = None,
    label_column: str | None = None,
    *,
    review_scope: str | None = None,
) -> Data:
    snapshot = None
    evaluation_only = False
    public_dataset = None
    if review_scope is not None:
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", review_scope)
            or source in (HISTORY, INBOX)
            or source.startswith(("lesson:", "dataset:"))
        ):
            raise KnackError("Use a short review scope with a local file.")
    if source in (HISTORY, INBOX):
        rows = sample(source)
        provenance = (
            "PolyAI BANKING77, CC BY 4.0 (subset)" if source == HISTORY else "Illustrative inputs"
        )
    elif source.startswith("dataset:"):
        if text_column is not None or label_column is not None:
            raise KnackError("Dataset columns are fixed at import. Omit both column choices.")
        from .datasets import load_dataset

        rows, snapshot, provenance, evaluation_only, public_dataset = load_dataset(ws, source)
    elif source.startswith("lesson:"):
        rows = _lesson(ws, source.removeprefix("lesson:"))
        provenance = "User-provided examples from chat"
    else:
        rows, snapshot = ws.read_snapshot(
            source, text_column=text_column, label_column=label_column
        )
        provenance = "Local file; only supplied labels and confirmed decisions count"
    if not rows:
        raise KnackError("No messages yet. Choose another source or add real examples.")
    if any(len(text) > 16384 for text, _ in rows):
        raise KnackError("Use short messages of at most 16,384 characters each.")
    # Different columns can produce identical pairs, notably two empty label columns.
    # Older correction logs omitted that distinction, so never infer their intended scope.
    fingerprint = hashlib.sha256(
        encode([source, snapshot, text_column, label_column, review_scope, rows])
    ).hexdigest()
    # A plain read is always the original input, never an implicit decision log.
    if review_scope is None:
        return Data(
            source,
            rows,
            fingerprint,
            0,
            provenance,
            evaluation_only=evaluation_only,
            public_dataset=public_dataset,
        )
    path = f".knack/labels/{fingerprint}"
    versions = {}
    for version in ws.children(path):
        record = read_record(ws, f"{path}/{check_version(version)}/decisions.json")
        for row, label in record["decisions"].items():
            index = int(row) - 1
            if index not in range(len(rows)):
                raise KnackError("A saved decision no longer matches this source.")
            rows[index] = (rows[index][0], category(label))
            versions[str(index + 1)] = version
    return Data(source, rows, fingerprint, len(versions), provenance, versions, review_scope)


def _review_rows(payload: bytes) -> Iterator[list[str]]:
    if len(payload) > _REVIEW_BYTES:
        raise KnackError("The review sheet is too large. Prepare a new sheet.")
    try:
        with io.StringIO(payload.decode("utf-8-sig"), newline="") as stream:
            reader = csv.reader(_table_lines(stream, ","), strict=True)
            if next(reader, None) != _REVIEW_COLUMNS:
                raise KnackError("Keep the original review columns. Save as a UTF-8 CSV.")
            yield from reader
    except (UnicodeDecodeError, csv.Error):
        raise KnackError("Save the review sheet as a valid UTF-8 CSV and try again.") from None


def _review_digest(rows: list[list[str]]) -> str:
    # Bind the displayed, formula-escaped cells, not their CSV quoting or row order.
    fixed = sorted(
        [cell.replace("\r\n", "\n").replace("\r", "\n") for cell in row[:3]] for row in rows
    )
    return hashlib.sha256(encode(fixed)).hexdigest()


def prepare_review(
    ws: Workspace,
    source: str,
    categories: list[str],
    count: int = 12,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    """Choose a mix of uncertain and random items locally. Hints are never labels."""
    if source in (HISTORY, INBOX) or source.startswith("lesson:"):
        raise KnackError("Review sheets are for your own local files. Choose a file to review.")
    if not 1 <= count <= 50:
        raise KnackError("Choose between 1 and 50 items to review.")
    options = list(dict.fromkeys(category(c) for c in categories))
    if not 2 <= len(options) <= MAX_LABELS:
        raise KnackError("Choose between 2 and 100 distinct categories.")
    if review_scope is None:
        review_scope = stamp()
    data = resolve(ws, source, text_column, label_column, review_scope=review_scope)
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
    return write_review(ws, data, options, chosen, text_column, label_column)


def write_review(
    ws: Workspace,
    data: Data,
    options: list[str],
    chosen: list[int],
    text_column: str | None,
    label_column: str | None,
) -> dict:
    """Write a blind decision sheet, independent of the sampling strategy."""
    source = data.source
    review = stamp()
    sheet = f"{RESULTS}/review-{review}.csv"
    ids = [str(i + 1) for i in chosen]
    payload = csv_bytes(
        _REVIEW_COLUMNS,
        [[str(i + 1), data.rows[i][0], data.rows[i][1] or "", "", review] for i in chosen],
    )
    digest = _review_digest(list(_review_rows(payload)))
    ws.save(sheet, payload)
    ws.save(
        f".knack/reviews/{review}.json",
        encode(
            {
                "source": source,
                "text_column": text_column,
                "label_column": label_column,
                "fingerprint": data.fingerprint,
                "review_scope": data.review_scope,
                "rows": ids,
                "categories": options,
                "digest": digest,
                "decision_versions": {row: data.decision_versions.get(row) for row in ids},
            }
        ),
    )
    return {
        "review_id": review,
        "file": sheet,
        "rows": ids,
        "categories": options,
        **({"review_scope": data.review_scope} if data.review_scope else {}),
        "next": (
            "Open the local sheet. Fill only the decision column, save in place, then ask to import "
            "the review ID. Or reply with row numbers and choices, not message text. Skip uncertain rows."
        ),
    }


def _review_data(ws: Workspace, sheet: dict) -> Data:
    if not sheet.get("review_scope"):
        raise KnackError("This older sheet has no decision scope. Prepare a new sheet.")
    data = resolve(
        ws,
        sheet["source"],
        sheet["text_column"],
        sheet["label_column"],
        review_scope=sheet["review_scope"],
    )
    if data.fingerprint != sheet["fingerprint"]:
        raise KnackError("The input changed. Prepare a new sheet so the row numbers match.")
    return data


def confirm_labels(ws: Workspace, review_id: str, decisions: dict[str, str]) -> dict:
    sheet = read_record(ws, f".knack/reviews/{check_version(review_id)}.json")
    if not decisions or any(
        k not in sheet["rows"] or v not in sheet["categories"] for k, v in decisions.items()
    ):
        raise KnackError("Use row numbers and exact categories from this review sheet.")
    data = _review_data(ws, sheet)
    ws.save(
        f".knack/labels/{data.fingerprint}/{stamp()}/decisions.json",
        encode({"review_id": review_id, "decisions": decisions}),
    )
    return _review_data(ws, sheet).preview()


def import_review(ws: Workspace, review_id: str) -> dict:
    """Import explicit decisions from a locally edited review sheet, never from hints."""
    review = check_version(review_id)
    sheet = read_record(ws, f".knack/reviews/{review}.json")
    if "digest" not in sheet:
        raise KnackError("This older sheet cannot be imported. Prepare a new sheet.")
    expected = set(sheet["rows"])
    seen = set()
    rows = []
    decisions = {}
    for cells in _review_rows(ws.load(f"{RESULTS}/review-{review}.csv")):
        if len(cells) != len(_REVIEW_COLUMNS) or cells[4] != review:
            raise KnackError(
                "Use the original CSV for this review ID and edit only decision cells."
            )
        row, _, _, decision, _ = cells
        if row not in expected or row in seen:
            raise KnackError("Keep all the original review rows and row numbers exactly once.")
        seen.add(row)
        rows.append(cells)
        if decision:
            if decision not in sheet["categories"]:
                raise KnackError("Use exact category names in decision cells, or leave them blank.")
            decisions[row] = decision
    if seen != expected or _review_digest(rows) != sheet["digest"]:
        raise KnackError("Review rows are missing or changed. Edit only the decision column.")
    if not decisions:
        raise KnackError("Fill at least one decision cell before importing the review.")

    data = _review_data(ws, sheet)
    if any(data.decision_versions.get(row) != sheet["decision_versions"][row] for row in decisions):
        raise KnackError(
            "A decision was recorded after this sheet was prepared. Prepare a new sheet."
        )
    for row, label in decisions.items():
        index = int(row) - 1
        data.rows[index] = (data.rows[index][0], label)
    data.confirmed += len(decisions.keys() - data.decision_versions.keys())
    result = data.preview()
    ws.save(
        f".knack/labels/{data.fingerprint}/{stamp()}/decisions.json",
        encode({"review_id": review, "decisions": decisions}),
    )
    return result
