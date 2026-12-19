import csv
import io
import json
from pathlib import Path

import pytest

from knack import sources
from knack.errors import KnackError
from knack.files import Workspace


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Workspace, Path, bytes]:
    source = tmp_path / "history.csv"
    original = (
        b'message,label\r\n"=private, first\r\nwith ""quotes""",Delivery\r\n'
        b'"Private second",Payment\r\nPrivate third,Delivery\r\n'
    )
    source.write_bytes(original)
    return Workspace(tmp_path), source, original


def _prepare(ws: Workspace, source: Path) -> tuple[dict, Path, list[list[str]]]:
    review = sources.prepare_review(
        ws, source.name, ["Delivery", "Payment"], review_scope="routing"
    )
    path = source.parent / review["file"]
    rows = list(csv.reader(io.StringIO(ws.load(review["file"]).decode(), newline="")))
    assert rows[0] == ["row", "message", "current_label", "decision", "review_id"]
    assert all(row[3] == "" and row[4] == review["review_id"] for row in rows[1:])
    return review, path, rows


def _save(path: Path, rows: list[list[str]], *, bom: bool = False, newline: str = "\r\n") -> None:
    with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as stream:
        csv.writer(stream, lineterminator=newline).writerows(rows)


def _records(ws: Workspace, source: Path) -> list[str]:
    data = sources.resolve(ws, source.name, review_scope="routing")
    return ws.children(f".knack/labels/{data.fingerprint}")


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_import_records_only_explicit_decisions(workspace, newline: str):
    ws, source, original = workspace
    review, path, rows = _prepare(ws, source)
    first = next(row for row in rows[1:] if row[0] == "1")
    assert first[1].startswith("'=")
    assert first[2] == "Delivery"
    first[3] = "Payment"
    for row in rows[1:]:
        row[1] = row[1].replace("\r\n", newline)
    _save(path, [rows[0], *reversed(rows[1:])], bom=True, newline=newline)

    result = sources.import_review(Workspace(source.parent), review["review_id"])
    assert result == sources.resolve(ws, source.name, review_scope="routing").preview()
    assert result["human_reviewed"] == 1
    assert result["labels"] == {"Delivery": 1, "Payment": 2}
    assert "Private" not in json.dumps(result) and "=private" not in json.dumps(result)
    assert source.read_bytes() == original
    assert len(_records(ws, source)) == 1


def test_partial_unlabeled_review(tmp_path: Path):
    ws = Workspace(tmp_path)
    source = tmp_path / "mail.txt"
    source.write_text("First message\nSecond message\n", encoding="utf-8")
    review, path, rows = _prepare(ws, source)
    rows[1][3] = "Delivery"
    _save(path, rows)
    result = sources.import_review(ws, review["review_id"])
    assert result["human_reviewed"] == result["unlabeled"] == 1
    assert result["labels"] == {"Delivery": 1}


@pytest.mark.parametrize(
    "change",
    [
        "blank",
        "missing",
        "duplicate",
        "extra",
        "changed_id",
        "swapped_cells",
        "changed_message",
        "changed_current_label",
        "bad_category",
        "whitespace_category",
        "header",
        "width",
        "blank_record",
        "quote",
        "bare_quote",
        "invalid_utf8",
        "oversized",
    ],
)
def test_rejects_invalid_review_before_any_write(workspace, change: str):
    ws, source, original = workspace
    review, path, rows = _prepare(ws, source)
    if change != "blank":
        rows[1][3] = "Payment"  # A valid choice must not get recorded if a later line is bad.
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1] = rows[-2][:]
    elif change == "extra":
        rows.append(["4", "Not sampled", "", "", review["review_id"]])
    elif change == "changed_id":
        rows[-1][0] = "0" + rows[-1][0]
    elif change == "swapped_cells":
        rows[-1][1], rows[-2][1] = rows[-2][1], rows[-1][1]
    elif change == "changed_message":
        rows[-1][1] += "Private revised"
    elif change == "changed_current_label":
        rows[-1][2] = "Not the original"
    elif change in {"bad_category", "whitespace_category"}:
        rows[-1][3] = "Private invalid" if change == "bad_category" else " Payment "
    elif change == "header":
        rows[0][3] = "choice"
    elif change == "width":
        rows[-1].append("extra cell")
    elif change == "blank_record":
        rows.append([])
    _save(path, rows)
    if change == "quote":
        path.write_bytes(path.read_bytes() + b'"unterminated\r\n')
    elif change == "bare_quote":
        path.write_bytes(path.read_bytes().replace(b",Payment,", b',Pay"ment,', 1))
    elif change == "invalid_utf8":
        path.write_bytes(path.read_bytes() + b"\xff")
    elif change == "oversized":
        path.write_bytes(b" " * (4 * 1024 * 1024 + 1))

    with pytest.raises(KnackError) as error:
        sources.import_review(ws, review["review_id"])
    assert "Private" not in str(error.value)
    assert _records(ws, source) == []
    assert source.read_bytes() == original


def test_rejects_swapped_sheets_even_with_identical_rows(workspace):
    ws, source, _ = workspace
    first, first_path, first_rows = _prepare(ws, source)
    _, _, second_rows = _prepare(ws, source)
    assert sorted(row[:3] for row in first_rows[1:]) == sorted(row[:3] for row in second_rows[1:])
    second_rows[1][3] = "Payment"
    _save(first_path, second_rows)
    with pytest.raises(KnackError, match="review ID"):
        sources.import_review(ws, first["review_id"])
    assert _records(ws, source) == []


def test_rejects_wrong_id_and_linked_sheet(workspace):
    ws, source, _ = workspace
    review, path, rows = _prepare(ws, source)
    for wrong_id in ("../history.csv", "an-id", sources.stamp()):
        with pytest.raises(KnackError):
            sources.import_review(ws, wrong_id)
    target = source.with_name("another.csv")
    rows[1][3] = "Payment"
    _save(target, rows)
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(KnackError, match="links"):
        sources.import_review(ws, review["review_id"])
    assert _records(ws, source) == []


def test_rejects_stale_input(workspace):
    ws, source, original = workspace
    review, path, rows = _prepare(ws, source)
    rows[1][3] = "Payment"
    _save(path, rows)
    source.write_bytes(original + b"Another message,Payment\r\n")
    with pytest.raises(KnackError, match="input changed"):
        sources.import_review(ws, review["review_id"])
    assert not (source.parent / ".knack" / "labels").exists()


def test_stale_decisions_do_not_overwrite_a_later_correction(workspace):
    ws, source, _ = workspace
    review, path, rows = _prepare(ws, source)
    first = next(row for row in rows[1:] if row[0] == "1")
    other = next(row for row in rows[1:] if row[0] == "2")
    first[3] = "Payment"
    other[3] = "Delivery"
    _save(path, rows)
    # An explicit confirmation of the same value is still a newer human decision.
    later = sources.confirm_labels(ws, review["review_id"], {"1": "Delivery"})
    assert later["human_reviewed"] == 1
    records = _records(ws, source)
    with pytest.raises(KnackError, match="decision was recorded"):
        sources.import_review(ws, review["review_id"])
    assert _records(ws, source) == records
    assert sources.resolve(ws, source.name, review_scope="routing").preview() == later

    first[3] = ""  # A history change on a skipped row does not block unrelated choices.
    _save(path, rows)
    assert sources.import_review(ws, review["review_id"])["human_reviewed"] == 2
    with pytest.raises(KnackError, match="decision was recorded"):
        sources.import_review(ws, review["review_id"])


def test_ambiguous_legacy_review_fails_closed(workspace):
    ws, source, _ = workspace
    review, path, rows = _prepare(ws, source)
    record = source.parent / ".knack" / "reviews" / f"{review['review_id']}.json"
    old_metadata = json.loads(record.read_bytes())
    for key in ("digest", "decision_versions", "review_scope"):
        del old_metadata[key]
    record.write_bytes(sources.encode(old_metadata))
    _save(path, [row[:3] for row in rows])
    with pytest.raises(KnackError, match="older sheet"):
        sources.import_review(ws, review["review_id"])
    with pytest.raises(KnackError, match="no decision scope"):
        sources.confirm_labels(ws, review["review_id"], {"1": "Payment"})
    assert _records(ws, source) == []
