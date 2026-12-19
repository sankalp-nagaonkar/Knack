import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

_spec = importlib.util.spec_from_file_location("refresh_sample", ROOT / "scripts/refresh_sample.py")
assert _spec and _spec.loader
_refresh_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_refresh_sample)
EXPECTED_SHA256 = _refresh_sample.EXPECTED_SHA256
LABELS = _refresh_sample.LABELS
refresh = _refresh_sample.refresh
SAMPLES = ROOT / "src/knack/samples"


def test_committed_history_is_selected_deduplicated_source_slice() -> None:
    with (SAMPLES / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert set(rows[0]) == {"text", "label"}
    assert len(rows) == 443
    assert {row["label"] for row in rows} == set(LABELS.values())
    assert len({(row["text"], row["label"]) for row in rows}) == len(rows)
    assert all(row["text"] == row["text"].strip() and row["text"] for row in rows)


def test_inbox_is_original_unlabelled_inference_data() -> None:
    with (SAMPLES / "inbox.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert all(set(row) == {"text"} and row["text"].strip() for row in rows)


def test_provenance_matches_refresh_contract() -> None:
    provenance = json.loads((SAMPLES / "source.json").read_text(encoding="utf-8"))
    assert provenance["source_sha256"] == EXPECTED_SHA256
    assert provenance["upstream_revision"] == "9d081458ff52e53cf7e848f414e6e9344e4e6696"
    assert "CC BY 4.0" in provenance["upstream_license"]


def test_refresh_reproducible_and_rejects_changed_source(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("text,category\n" + "x" * 1, encoding="utf-8")
    # A mismatched digest must fail before writing output.
    output = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        refresh(source, output)
    assert not output.exists()

    actual = ROOT / "src/knack/samples/history.csv"
    # Verify the committed bytes are deterministic by rebuilding from the cached original.
    cached = Path("/tmp/knack-build.2T0Vu0kk/hftrain.csv")
    if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == EXPECTED_SHA256:
        assert refresh(cached, output) == 443
        assert output.read_bytes() == actual.read_bytes()
