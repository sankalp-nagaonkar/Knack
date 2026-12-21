"""Versioned tuning against controlled labels, without downloads or private data."""

import json
import os
from importlib.util import find_spec
from pathlib import Path

import pytest

from knack import laya_engine, sources, tuning, workflow
from knack.errors import KnackError
from knack.files import Workspace, csv_bytes

_NAME = "mail"
_LABELS = ["Orchard", "Workshop"]
_TASK = "Sort orchard and workshop notes."
_WEIGHTS = "model.safetensors"


def _rows(batch: str, count: int = 10) -> list[tuple[str, str]]:
    return [
        (f"{words} {batch} {i}", label)
        for label, words in zip(_LABELS, ["apple tree fruit", "drill hammer tool"], strict=True)
        for i in range(count)
    ]


def _save(ws: Workspace, name: str, rows: list[tuple[str, str]]) -> str:
    ws.save(name, csv_bytes(["text", "label"], [list(row) for row in rows]))
    return name


def _fit(ws: Workspace, backend: workflow.Backend = "system1") -> dict:
    source = _save(ws, "original.csv", _rows("original", 20))
    result = workflow.fit_and_evaluate(ws, _NAME, _TASK, source, backend=backend)
    assert result["status"] == "saved", result
    return result


def _tree(root: Path) -> dict[Path, bytes]:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _truth(text: str) -> str:
    return _LABELS[0 if text.casefold().startswith("apple") else 1]


def _correct(text: str) -> dict:
    return {"label": _truth(text), "score": 0.99, "review": False}


@pytest.fixture
def saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Workspace, dict]:
    """Replace just the optional engine; use real splits, scoring and receipts."""
    ws = Workspace(tmp_path)

    def train(rows: list[tuple[str, str]], labels: list[str]) -> tuple[dict, dict]:
        assert labels == _LABELS
        return dict.fromkeys(laya_engine._FILES, b"original"), {"train_rows": len(rows)}

    def update(
        files: dict[str, bytes], labels: list[str], rows: list[tuple[str, str]], *, epochs: int
    ) -> tuple[dict, dict]:
        assert labels == _LABELS
        return files | {_WEIGHTS: files[_WEIGHTS] + b" updated"}, {
            "train_rows": len(rows),
            "epochs": epochs,
        }

    def predict(files: dict[str, bytes], labels: list[str], texts: list[str]) -> list[dict]:
        assert labels == _LABELS
        return [_correct(text) for text in texts]

    monkeypatch.setattr(laya_engine, "train", train)
    monkeypatch.setattr(laya_engine, "fine_tune", update)
    monkeypatch.setattr(laya_engine, "predict_batch", predict)
    return ws, _fit(ws)


@pytest.mark.parametrize(
    ("gate", "stage", "reason"),
    [
        ("goal", "validation", "required macro F1 on validation"),
        ("goal", "holdout", "required macro F1 on holdout"),
        ("macro", "validation", "reduced macro F1"),
        ("recall", "validation", "fewer examples right in a category"),
        ("errors", "holdout", "more errors without review"),
        ("coverage", "holdout", "sorted fewer holdout examples correctly without review"),
    ],
)
def test_failed_gates_keep_only_the_parent(
    saved: tuple[Workspace, dict],
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
    stage: str,
    reason: str,
) -> None:
    ws, parent = saved
    # The disjoint check splits into five examples of each class per stage.
    update = _save(ws, "update.csv", _rows("update", 1)[:1])
    check = _save(ws, "check.csv", _rows("check"))
    calls: list[list[str]] = []

    def predict(files: dict[str, bytes], labels: list[str], texts: list[str]) -> list[dict]:
        current = "validation" if len(calls) < 2 else "holdout"
        calls.append(texts)
        answers = [_correct(text) for text in texts]
        if current != stage:
            return answers
        candidate = files[_WEIGHTS] != b"original"
        left = [i for i, text in enumerate(texts) if _truth(text) == labels[0]]
        right = [i for i, text in enumerate(texts) if _truth(text) == labels[1]]
        if gate == "goal" and candidate:
            for i in right:
                answers[i]["label"] = labels[0]
        elif gate == "macro" and candidate:
            answers[right[0]]["label"] = labels[0]
        elif gate == "recall":
            # Macro F1 improves overall while Orchard recall drops.
            for i in left[:1] if candidate else right[:3]:
                answers[i]["label"] = labels[1 if candidate else 0]
        elif gate == "errors":
            # The same wrong prediction was previously flagged for review.
            answers[right[0]].update(label=labels[0], review=not candidate)
        elif gate == "coverage" and candidate:
            answers[right[0]]["review"] = True
        return answers

    monkeypatch.setattr(laya_engine, "predict_batch", predict)
    result = tuning.fine_tune(
        ws, _NAME, update, check_source=check, min_f1=None if gate == "goal" else 0.0
    )
    assert result["status"] == "target_missed" and result["selected"] is None
    assert result["min_f1"] == (parent["min_f1"] if gate == "goal" else 0.0)
    assert reason in result["reason"]
    assert result["parent_version"] == parent["version"]
    assert json.loads(ws.load(result["report"]))["reason"] == result["reason"]
    assert len(calls) == (2 if stage == "validation" else 4)
    assert calls[0] == calls[1]
    if stage == "holdout":
        assert calls[2] == calls[3] and set(calls[0]).isdisjoint(calls[2])
    else:
        assert "test" not in result and "holdout" not in result["comparison"]
    assert ws.children("Knack Results/models/mail") == [parent["version"]]
    assert [m["version"] for m in workflow.list_models(ws, _NAME)["models"]] == [parent["version"]]


def test_history_rollback_grandchild_and_cumulative_assessment(
    saved: tuple[Workspace, dict], tmp_path: Path
) -> None:
    ws, parent = saved
    root = tmp_path
    parent_version = parent["version"]
    original_receipt = f".knack/models/{_NAME}/{parent_version}/receipt.json"
    original_index = f".knack/indexes/{_NAME}/{parent_version}.bin"
    original = {name: ws.load(name) for name in (original_receipt, original_index, "original.csv")}
    parent_files = _tree(root / parent["folder"])
    update = _rows("update", 1)[:1]  # A separate check permits single-class training.
    duplicate = (update[0][0].upper() + "!", update[0][1])
    old = _rows("original", 1)[:1]
    update_name = _save(ws, "update.csv", update + [duplicate, ("unchecked note", "")] + old)
    check = _rows("check")
    check_name = _save(ws, "check.csv", check + update + old)
    child = tuning.fine_tune(ws, _NAME, update_name, check_source=check_name)
    assert child["status"] == "saved", child
    assert child["split"] == {"train": 1, "validation": 10, "test": 10}
    assert child["data_counts"] == {
        "rows": 4,
        "tested": 1,
        "duplicates": 1,
        "seen": 1,
        "unlabeled": 1,
        "check": {"rows": 22, "tested": 20, "duplicates": 0, "seen": 2, "unlabeled": 0},
    }
    child_version = child["version"]
    card = json.loads(ws.load(child["report"]))
    assert card["operation"] == "fine_tune" and card["parent_version"] == parent_version
    assert card["parent_files_sha256"] == json.loads(original[original_receipt])["files"]
    assert child["activation"] == "candidate"
    assert workflow.list_models(ws)["models"][0]["version"] == parent_version
    workflow.use_version(ws, _NAME, child_version)
    assert workflow.list_models(Workspace(root))["models"][0]["version"] == child_version
    batch = _save(ws, "batch.csv", _rows("batch", 1))
    all_before = _tree(root)
    assert workflow.use_version(ws, _NAME, parent_version)["status"] == "selected"
    after = _tree(root)
    assert {path: after[path] for path in all_before} == all_before
    added = set(after) - set(all_before)
    assert len(added) == 1 and next(iter(added)).parts[:3] == (".knack", "selections", _NAME)
    assert workflow.list_models(Workspace(root))["models"][0]["version"] == parent_version
    assert workflow.run_saved(ws, _NAME, batch)["version"] == parent_version
    assert workflow.run_saved(ws, _NAME, batch, version=child_version)["version"] == child_version

    # Explicit ancestry is independent of the rollback selection.
    later = _rows("later")
    grandchild = tuning.fine_tune(ws, _NAME, _save(ws, "later.csv", later), version=child_version)
    assert grandchild["status"] == "saved", grandchild
    grandchild_version = grandchild["version"]
    assert ws.load(f"{grandchild['folder']}/{_WEIGHTS}") == b"original updated updated"
    assert workflow.list_models(ws)["models"][0]["version"] == parent_version
    workflow.use_version(ws, _NAME, grandchild_version)
    history = workflow.list_models(ws, _NAME)["models"]
    assert [(m["version"], m["parent_version"], m["active"]) for m in history] == [
        (grandchild_version, child_version, True),
        (child_version, parent_version, False),
        (parent_version, None, False),
    ]
    assert workflow.run_saved(ws, _NAME, batch)["version"] == grandchild_version

    stale = _rows("original", 20) + update + check + later
    with pytest.raises(KnackError, match="fresh labeled"):
        workflow.assess_saved(ws, _NAME, _save(ws, "stale.csv", stale))
    mixed = _save(ws, "assessment.csv", stale + _rows("assessment", 1))
    assessed = workflow.assess_saved(ws, _NAME, mixed)
    assert (assessed["seen"], assessed["tested"], assessed["version"]) == (
        len(stale),
        2,
        grandchild_version,
    )

    # With no version argument, training starts from the selected parent.
    workflow.use_version(ws, _NAME, parent_version)
    sibling = tuning.fine_tune(ws, _NAME, update_name, check_source=check_name)
    assert sibling["status"] == "saved" and sibling["parent_version"] == parent_version
    assert workflow.list_models(ws)["models"][0]["version"] == parent_version
    assert _tree(root / parent["folder"]) == parent_files
    assert {name: ws.load(name) for name in original} == original


def test_missing_runtime_cannot_replace_working_default(saved, monkeypatch):
    ws, optional = saved
    compact = workflow.fit_and_evaluate(ws, _NAME, _TASK, "original.csv", backend="builtin")
    assert compact["activation"] == "active"

    def unavailable(files, labels, messages):
        assert messages == []
        raise ImportError

    monkeypatch.setattr(laya_engine, "predict_batch", unavailable)
    with pytest.raises(KnackError, match="optional system1 runtime"):
        workflow.use_version(ws, _NAME, optional["version"])
    assert not ws.children(f".knack/selections/{_NAME}")
    assert workflow.run_saved(ws, _NAME, "original.csv")["version"] == compact["version"]
    workflow.use_version(ws, _NAME, compact["version"])


def test_non_system1_parent_is_not_tunable(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    parent = _fit(ws, "builtin")
    assert workflow.use_version(ws, _NAME, parent["version"])["version"] == parent["version"]
    with pytest.raises(KnackError, match="supervised System 1"):
        tuning.fine_tune(ws, _NAME, "original.csv")


def test_interrupted_publication_and_missing_index_preserve_default(saved, tmp_path, monkeypatch):
    ws, parent = saved
    version = parent["version"]
    with monkeypatch.context() as changes:

        def fail(*args, **kwargs):
            raise OSError("interrupted")

        changes.setattr(os, "rename", fail)
        with pytest.raises(KnackError, match="publish"):
            workflow.use_version(ws, _NAME, version)
        with pytest.raises(KnackError, match="publish"):
            workflow.fit_and_evaluate(ws, _NAME, _TASK, "original.csv", backend="builtin")
    assert not ws.children(f".knack/selections/{_NAME}")
    assert ws.children(f".knack/models/{_NAME}") == [version]
    assert workflow.list_models(Workspace(tmp_path))["models"][0]["version"] == version
    receipt = tmp_path / ".knack" / "models" / _NAME / version / "receipt.json"
    data = json.loads(receipt.read_bytes())
    del data["index_sha256"]
    receipt.write_text(json.dumps(data))
    with pytest.raises(KnackError, match="index"):
        workflow.use_version(ws, _NAME, version)
    assert not ws.children(f".knack/selections/{_NAME}")


def test_reserved_holdout_cannot_gate_an_update(saved, monkeypatch):
    ws, parent = saved
    update = _save(ws, "fresh.csv", _rows("update", 1))
    check = _save(ws, "check.csv", _rows("check"))

    def reserved(ws, source, *args, **kwargs):
        result = sources.resolve(ws, source, *args, **kwargs)
        result.evaluation_only = source == check
        return result

    monkeypatch.setattr(workflow, "resolve", reserved)
    with pytest.raises(KnackError, match="training split"):
        tuning.fine_tune(ws, _NAME, update, check_source=check)
    assert workflow.list_models(ws)["models"][0]["version"] == parent["version"]


def test_changed_index_blocks_selection_and_tuning(
    saved: tuple[Workspace, dict], tmp_path: Path
) -> None:
    ws, parent = saved
    update = _save(ws, "update.csv", _rows("update"))
    child = tuning.fine_tune(ws, _NAME, update)
    assert child["status"] == "saved", child
    index = tmp_path / f".knack/indexes/{_NAME}/{parent['version']}.bin"
    index.write_bytes(index.read_bytes() + b"edited")
    for action in (
        lambda: workflow.use_version(ws, _NAME, parent["version"]),
        lambda: tuning.fine_tune(ws, _NAME, update, version=parent["version"]),
    ):
        with pytest.raises(KnackError, match="assessment index changed"):
            action()
    assert not ws.children(f".knack/selections/{_NAME}")
    assert workflow.list_models(ws)["models"][0]["version"] == parent["version"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("foreign label", "only categories"),
        ("conflicting duplicate", "different assessment labels"),
        ("conflicting check", "disagree on a label"),
        ("missing fresh check class", "every model category"),
    ],
)
def test_rejects_invalid_labels_before_training(
    saved: tuple[Workspace, dict], monkeypatch: pytest.MonkeyPatch, change: str, reason: str
) -> None:
    ws, _ = saved
    update = _rows("update", 1)
    check = _rows("check")
    if change == "foreign label":
        update[0] = (update[0][0], "Foreign")
    elif change == "conflicting check":
        check.append((update[0][0].upper() + "!", _LABELS[1]))
    elif change == "conflicting duplicate":
        update.append((update[0][0].upper() + "!", _LABELS[1]))
    else:
        # All of the Orchard checks are already in the proposed update.
        update.extend(row for row in check if row[1] == _LABELS[0])

    def fail(*args, **kwargs):
        pytest.fail("Invalid labels must be rejected before tuning")

    monkeypatch.setattr(laya_engine, "fine_tune", fail)
    with pytest.raises(KnackError, match=reason):
        tuning.fine_tune(
            ws, _NAME, _save(ws, "update.csv", update), check_source=_save(ws, "check.csv", check)
        )


def test_update_reuses_only_explicit_matching_review_scope(saved: tuple[Workspace, dict]) -> None:
    ws, _ = saved
    rows = _rows("update")
    source = _save(ws, "reviewed.csv", [(text, "") for text, _ in rows])
    sheet = sources.prepare_review(ws, source, _LABELS, count=len(rows), review_scope="same-task")
    sources.confirm_labels(
        ws, sheet["review_id"], {str(i): label for i, (_, label) in enumerate(rows, 1)}
    )
    for scope in (None, "another-task"):
        with pytest.raises(KnackError, match="fresh labeled"):
            tuning.fine_tune(ws, _NAME, source, review_scope=scope)
    result = tuning.fine_tune(ws, _NAME, source, review_scope="same-task")
    assert result["status"] == "saved", result
    card = json.loads(ws.load(result["report"]))
    assert card["review_scope"] == "same-task" and card["human_reviewed"] == len(rows)
    assert len(card["decision_versions"]) == len(rows)
    assert card["effective_rows_sha256"] == workflow._sha(sources.encode(rows))
    assert set(card["split_sha256"]) == {"train", "validation", "holdout"}
    assert workflow.preview(ws, source)["unlabeled"] == len(rows)


@pytest.mark.skipif(find_spec("laya") is None, reason="optional system1 extra")
def test_real_cpu_continue_and_reload(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    parent = _fit(ws)
    update = _save(ws, "update.csv", _rows("update"))
    result = tuning.fine_tune(ws, _NAME, update, epochs=1)
    assert result["status"] == "saved", result
    assert result["test"]["macro_f1"] == 1.0 and result["test"]["auto_errors"] == 0
    assert ws.load(f"{result['folder']}/{_WEIGHTS}") != ws.load(f"{parent['folder']}/{_WEIGHTS}")
    batch = _save(ws, "batch.csv", _rows("fresh", 1))
    workflow.use_version(ws, _NAME, result["version"])
    reloaded = workflow.run_saved(Workspace(tmp_path), _NAME, batch)
    assert reloaded["version"] == result["version"]
    assert reloaded["sorted"] == dict.fromkeys(_LABELS, 1)
    assert reloaded["needs_review"] == 0
