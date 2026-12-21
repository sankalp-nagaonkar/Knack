import csv
import json
from copy import deepcopy
from hashlib import sha256
from importlib.resources import files

import pytest

from knack.assessment import assess, combine_indexes, fresh_rows, index_bytes
from knack.errors import KnackError
from knack.learning import fit


def test_valid_histories_can_exceed_one_models_limit_when_comparing(monkeypatch):
    monkeypatch.setattr("knack.assessment._MAX_INDEX_ROWS", 2)
    indexes = [
        index_bytes([(prefix + "1", "a"), (prefix + "2", "b")]) for prefix in ("left", "right")
    ]
    rows, counts = fresh_rows(
        ["a", "b"], indexes, [("left1", "a"), ("right2", "b"), ("new", "a"), ("different", "b")]
    )
    assert counts["seen"] == 2 and rows == [("new", "a"), ("different", "b")]
    with pytest.raises(KnackError, match="combined history"):
        combine_indexes(indexes)


_FITTED = [("old billing receipt", "billing"), ("old delivery request", "delivery")]


@pytest.fixture
def model() -> dict:
    return {
        "format": "knack-text-v1",
        "labels": ["billing", "delivery"],
        "features": "binary",
        "bias": [0.0, 0.0],
        "weights": {"billing": [0.0, -4.0], "delivery": [-4.0, 0.0]},
    }


def test_index_is_a_deterministic_private_set() -> None:
    index = index_bytes(_FITTED)
    assert index == index_bytes(
        [(_FITTED[1][0], "different"), ("ＯＬＤ Billing—Receipt!", "category"), _FITTED[0]]
    )
    assert all(value.encode() not in index for row in _FITTED for value in row)


@pytest.mark.parametrize("examples", [[], [("text", "  ")], [(" ", "label")]])
def test_index_requires_labeled_nonblank_input(examples: list[tuple[str, str]]) -> None:
    with pytest.raises(KnackError):
        index_bytes(examples)


def test_index_limits_input_size_even_with_duplicates() -> None:
    row = _FITTED[0]
    assert index_bytes([row] * 100_000) == index_bytes([row])
    with pytest.raises(KnackError, match="100,000"):
        index_bytes([row] * 100_001)


def test_rejects_corrupt_or_noncanonical_indexes(model: dict) -> None:
    index = index_bytes(_FITTED)
    width = sha256().digest_size
    header, first, second = (
        index[: -3 * width],
        index[-3 * width : -2 * width],
        index[-2 * width : -width],
    )

    def seal(body: bytes) -> bytes:
        return body + sha256(body).digest()

    for bad in (
        b"",
        index[:-1],
        index + b"x",
        index[: len(header)] + bytes([first[0] ^ 1]) + index[len(header) + 1 :],
        seal(b"other-version\0" + first),
        seal(header),
        seal(header + second + first),
        seal(header + first + first),
        seal(header + first * 100_001),
    ):
        with pytest.raises(KnackError, match="Invalid assessment index"):
            assess(model, bad, [])


def test_assess_counts_exclusions_and_reports_frozen_model_evidence(model: dict) -> None:
    rows = [
        ("Billing secret", " billing "),
        ("ＢＩＬＬＩＮＧ—SECRET!", "billing"),
        ("OLD BILLING RECEIPT", "billing"),
        ("old billing receipt!", "billing"),
        ("old billing receipt", None),
        ("billing typo", "delivery"),
        ("unclear message", "billing"),
        ("billing typo", "  "),
    ]
    original = deepcopy((model, rows))
    report = assess(model, index_bytes(_FITTED), rows)
    assert (model, rows) == original
    assert {key: value for key, value in report.items() if key != "test"} == {
        "rows": 8,
        "tested": 3,
        "duplicates": 1,
        "seen": 2,
        "unlabeled": 2,
        "auto_accuracy": 0.5,
    }
    test = report["test"]
    assert test["accuracy"] == pytest.approx(2 / 3)
    assert test["macro_f1"] == pytest.approx(0.4)
    assert test["review_rate"] == pytest.approx(1 / 3)
    assert (test["auto_sorted"], test["auto_errors"]) == (2, 1)
    assert test["mistakes"] == [{"actual": "delivery", "predicted": "billing", "count": 1}]
    serialized = json.dumps(report, allow_nan=False)
    assert all(text not in serialized for text, _ in rows)


def test_all_reviews_have_no_automatic_accuracy(model: dict) -> None:
    rows = [("unknown one", "billing"), ("unknown two", "delivery")]
    report = assess(model, index_bytes(_FITTED), rows)
    assert report["test"]["review_rate"] == 1
    assert report["test"]["auto_sorted"] == 0
    assert report["auto_accuracy"] is None


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([], "fresh labeled messages"),
        ([("old billing receipt", "billing"), ("unlabeled", None)], "fresh labeled messages"),
        ([("new", "billing"), ("old delivery request", "delivery")], "every model category"),
        ([("new", "private unknown label")], "only categories"),
        ([("old billing receipt", "private unknown label")], "only categories"),
        ([("new", "billing"), ("NEW!", "delivery")], "different assessment labels"),
        (
            [(_FITTED[0][0], "billing"), ("OLD BILLING RECEIPT", "delivery")],
            "different assessment labels",
        ),
        ([(" ", "billing")], "nonblank text"),
        ([("new", 1)], "text or no value"),
        (["private malformed row"], "optional label"),
    ],
)
def test_rejects_invalid_batches_safely(model: dict, rows: list, error: str) -> None:
    with pytest.raises(KnackError, match=error) as exc:
        assess(model, index_bytes(_FITTED), rows)
    assert "private" not in str(exc.value)


def test_bundled_history_held_back_before_fit() -> None:
    sample = files("knack").joinpath("samples", "history.csv")
    with sample.open(encoding="utf-8", newline="") as stream:
        history = [(row["text"], row["label"]) for row in csv.DictReader(stream)]
    fitted = []
    fresh = []
    for label in sorted({label for _, label in history}):
        examples = [row for row in history if row[1] == label]
        fresh.extend(examples[::5])
        fitted.extend(row for i, row in enumerate(examples) if i % 5 != 0)
    model, _ = fit(fitted, backend="builtin")
    assert model is not None
    snapshot = deepcopy(model)
    report = assess(model, index_bytes(fitted), fitted + fresh)
    assert model == snapshot
    assert report["rows"] == len(history)
    assert report["seen"] == len(fitted)  # Includes fit's internal validation and holdout.
    assert report["tested"] == len(fresh)
    assert not report["duplicates"] and not report["unlabeled"]
    per_label = report["test"]["per_label"]
    assert {label: entry["support"] for label, entry in per_label.items()} == {
        label: sum(actual == label for _, actual in fresh) for label in model["labels"]
    }
