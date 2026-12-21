import csv
import io
import json
from pathlib import Path

import pytest

from knack import assessment, benchmark, sources, workflow
from knack.errors import KnackError
from knack.files import Workspace

_APPLE = "Private category alpha"
_BANANA = "Private category beta"
_SOURCE = "secret-audit.csv"
_TEXT = "sensitive content column"
_LABEL = "sensitive decision column"
_TASK = "Private task directions"


def _csv(ws: Workspace, path: str, rows: list[tuple[str, str]]) -> None:
    table = io.StringIO()
    csv.writer(table).writerows([(_TEXT, _LABEL), *rows])
    ws.save(path, table.getvalue().encode())


def _compare(ws: Workspace, refs: list[str], **kwargs) -> dict:
    return benchmark.compare(ws, _SOURCE, refs, text_column=_TEXT, label_column=_LABEL, **kwargs)


@pytest.fixture
def saved(tmp_path: Path) -> tuple[Workspace, str, str]:
    ws = Workspace(tmp_path)
    versions = []
    for history in ("first", "second"):
        path = f"{history}.csv"
        _csv(
            ws,
            path,
            [
                (f"{fruit} {fruit} {history} {i}", label)
                for fruit, label in (("apple", _APPLE), ("banana", _BANANA))
                for i in range(20)
            ],
        )
        fit = workflow.fit_and_evaluate(
            ws, "fruit", _TASK, path, text_column=_TEXT, label_column=_LABEL, backend="builtin"
        )
        assert fit["status"] == "saved"
        versions.append(fit["version"])
    return ws, *versions


def test_compare_common_fresh_rows_and_private_evidence(saved, monkeypatch):
    ws, old, latest = saved
    rows = [
        ("apple apple first 1", _APPLE),  # Seen only by old.
        ("banana banana second 2", _BANANA),  # Seen only by latest.
        ("APPLE apple SECOND 10!", _APPLE),  # A normalized copy of a latest-version holdout.
        ("apple apple extra", _APPLE),
        ("APPLE APPLE extra!", _APPLE),
        ("banana banana extra", _BANANA),
        ("apple apple different", _BANANA),  # Deliberately wrong automated decision.
        ("unrecognizable novel input", _APPLE),  # Abstention.
        ("private unlabeled text", ""),
    ]
    _csv(ws, _SOURCE, rows)
    read = ws.load(_SOURCE)
    original_restore = workflow._restore
    restored = []

    def restore(workspace, name, version):
        restored.append((name, version))
        return original_restore(workspace, name, version)

    def no_fit(*_args, **_kwargs):
        pytest.fail("A benchmark must not fit a model")

    monkeypatch.setattr(workflow, "_restore", restore)
    monkeypatch.setattr(workflow.learning, "fit", no_fit)
    summary = _compare(ws, [f"fruit@{old}", "fruit"], repeats=2)
    assert restored == [("fruit", old), ("fruit", None)]
    assert [summary[k] for k in ("rows", "tested", "seen", "duplicates", "unlabeled")] == [
        9,
        4,
        3,
        1,
        1,
    ]
    assert [model["version"] for model in summary["models"]] == [old, latest]
    for model in summary["models"]:
        assert model["accuracy"] in (0.5, 0.75)
        assert 0 < model["macro_f1"] <= 1
        assert model["review_rate"] == 0.25
        assert model["auto_errors"] == 1 and model["auto_sorted"] == 3
        assert model["auto_accuracy"] == pytest.approx(2 / 3)
        assert model["median_batch_ms"] > 0 and model["items_per_second"] > 0
    public = json.dumps(summary)
    for private in (_APPLE, _BANANA, _SOURCE, _TASK, _TEXT, _LABEL, *(text for text, _ in rows)):
        assert private not in public
    assert "mistakes" not in public and "per_label" not in public
    report = json.loads(ws.load(summary["report"]))
    assert report["format"] == "knack-benchmark-v1"
    assert summary["report"] == f"Knack Results/benchmark-{report['version']}.json"
    assert report["spec"] == {
        "models": [f"fruit@{old}", f"fruit@{latest}"],
        "repeats": 2,
        "source": _SOURCE,
        "text_column": _TEXT,
        "label_column": _LABEL,
        "review_scope": None,
    }
    assert report["input_fingerprint"] == sources.resolve(ws, _SOURCE, _TEXT, _LABEL).fingerprint
    assert report["scored_rows_sha256"] == workflow._sha(
        sources.encode([rows[i] for i in (3, 5, 6, 7)])
    )
    for model in report["models"]:
        version = model["version"]
        payload = ws.load(f"Knack Results/models/fruit/{version}/model.json")
        assert model["files_sha256"] == {"model.json": workflow._sha(payload)}
        assert model["model_bytes"] == len(payload)
        assert model["index_sha256"] == workflow._sha(
            ws.load(workflow._index_path("fruit", version))
        )
        assert len(model["batch_ns"]) == 2 and min(model["batch_ns"]) > 0
        assert set(model["per_label"]) == {_APPLE, _BANANA}
        assert model["mistakes"]
    repeated = _compare(ws, report["spec"]["models"])
    assert repeated["report"] != summary["report"]
    assert (
        json.loads(ws.load(repeated["report"]))["scored_rows_sha256"]
        == report["scored_rows_sha256"]
    )
    assert ws.load(_SOURCE) == read
    assert workflow.list_models(ws, "fruit")["models"][0]["version"] == latest


def test_median_measures_entire_predict_call_and_all_review_is_defined(saved, monkeypatch):
    ws, _, _ = saved
    _csv(ws, _SOURCE, [("novel vocabulary", _APPLE), ("unseen phrase", _BANANA)])
    original = workflow._predict
    calls = []
    timeline = iter([0, 6_000_000, 10_000_000, 12_000_000, 20_000_000, 24_000_000])

    def clock():
        calls.append("clock")
        return next(timeline)

    def predict(*args):
        calls.append("predict")
        return original(*args)

    monkeypatch.setattr(benchmark, "perf_counter_ns", clock)
    monkeypatch.setattr(workflow, "_predict", predict)
    result = _compare(ws, ["fruit"], repeats=3)
    assert calls == ["clock", "predict", "clock"] * 3
    model = result["models"][0]
    assert model["median_batch_ms"] == 4
    assert model["items_per_second"] == 500
    assert model["auto_sorted"] == model["auto_errors"] == 0
    assert model["review_rate"] == 1 and model["auto_accuracy"] is None


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("apple apple first 1", _APPLE), ("banana banana second 2", _BANANA)], "fresh"),
        ([("apple differs", _APPLE)], "every model category"),
        (
            [("apple differs", _APPLE), ("banana differs", "Unrecognized category")],
            "only categories",
        ),
        ([("apple differs", _APPLE), ("APPLE differs!", _BANANA)], "different .* labels"),
    ],
)
def test_invalid_shared_cohort_is_rejected(saved, rows, message):
    ws, old, _ = saved
    _csv(ws, _SOURCE, rows)
    with pytest.raises(KnackError, match=message):
        _compare(ws, [f"fruit@{old}", "fruit"])


@pytest.mark.parametrize("kind", ["legacy", "missing", "changed", "malformed"])
def test_saved_index_must_be_current_and_intact(tmp_path, saved, kind):
    ws, _, latest = saved
    index = tmp_path / workflow._index_path("fruit", latest)
    receipt = tmp_path / f".knack/models/fruit/{latest}/receipt.json"
    fields = json.loads(receipt.read_bytes())
    expected = "assessment index"
    if kind == "legacy":
        fields.pop("index_sha256")
        receipt.write_bytes(sources.encode(fields))
    elif kind == "missing":
        index.unlink()
    elif kind == "changed":
        index.write_bytes(assessment.index_bytes([("some replacement text", _APPLE)]))
    else:
        index.write_bytes(b"not a valid index")
        fields["index_sha256"] = workflow._sha(index.read_bytes())
        receipt.write_bytes(sources.encode(fields))
    _csv(ws, _SOURCE, [("apple fresh", _APPLE), ("banana fresh", _BANANA)])
    with pytest.raises(KnackError, match=expected):
        _compare(ws, ["fruit"])
    assert list((tmp_path / "Knack Results").glob("benchmark-*.json")) == []


def test_changed_model_is_rejected_before_prediction(tmp_path, saved):
    ws, old, _ = saved
    model = tmp_path / f"Knack Results/models/fruit/{old}/model.json"
    model.write_bytes(model.read_bytes() + b"\n")
    with pytest.raises(KnackError, match="model has changed"):
        _compare(ws, [f"fruit@{old}", "fruit"])
    assert list((tmp_path / "Knack Results").glob("benchmark-*.json")) == []


def test_review_scope_must_be_explicit_and_source_bound(saved):
    ws, _, _ = saved
    _csv(ws, _SOURCE, [("apple fresh", _APPLE), ("banana fresh", "")])
    sheet = sources.prepare_review(
        ws,
        _SOURCE,
        [_APPLE, _BANANA],
        text_column=_TEXT,
        label_column=_LABEL,
        review_scope="apples",
    )
    sources.confirm_labels(ws, sheet["review_id"], {"2": _BANANA})
    for scope in (None, "other"):
        with pytest.raises(KnackError, match="every model category"):
            _compare(ws, ["fruit"], review_scope=scope)
    result = _compare(ws, ["fruit"], review_scope="apples")
    report = json.loads(ws.load(result["report"]))
    assert result["tested"] == 2 and report["human_reviewed"] == 1
    assert set(report["decision_versions"]) == {"2"}
    assert "apples" not in json.dumps(result)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("models", []),
        ("models", ["fruit"] * 6),
        ("models", ["fruit@"]),
        ("models", ["Fruit"]),
        ("models", ["fruit@missing"]),
        ("repeats", True),
        ("repeats", 0),
        ("repeats", 6),
        ("source", "demo:history"),
        ("source", "lesson:fruit"),
    ],
)
def test_invalid_benchmark_spec(tmp_path, field, value):
    args = {"source": _SOURCE, "models": ["fruit"], "repeats": 1, field: value}
    with pytest.raises(KnackError):
        benchmark.compare(Workspace(tmp_path), **args)


@pytest.mark.parametrize("kind", ["labels", "vision"])
def test_incompatible_models_fail_before_reading_source(saved, monkeypatch, kind):
    ws, old, _ = saved
    original = workflow._restore

    def restore(workspace, name, version):
        resolved, receipt, config, artifacts = original(workspace, name, version)
        if version == old:
            if kind == "labels":
                config["labels"] = [_APPLE, "Another category"]
            else:
                receipt["recipe"] = "vision"
        return resolved, receipt, config, artifacts

    monkeypatch.setattr(workflow, "_restore", restore)
    with pytest.raises(KnackError, match="same categories" if kind == "labels" else "only text"):
        _compare(ws, [f"fruit@{old}", "fruit"])
