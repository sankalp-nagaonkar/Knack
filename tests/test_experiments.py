import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from knack import experiments, workflow
from knack.errors import KnackError
from knack.files import Workspace

_TRAIN = {
    "op": "train",
    "id": "fit",
    "name": "fruit",
    "task": "Sort fruit",
    "source": "train.csv",
    "backend": "builtin",
}
_RUN = {"op": "run", "model": "@fit", "source": "queue.txt"}
_BENCH = {"op": "benchmark", "models": ["@fit"], "source": "test.csv", "repeats": 2}
_ASSESS = {"op": "assess", "model": "@fit", "source": "test.csv", "min_f1": 1}


def _plan(ws: Workspace, *steps: dict, name: str = "plan.json") -> bytes:
    raw = json.dumps({"format": "knack-run-v1", "steps": steps}).encode()
    ws.save(name, raw)
    return raw


def _inputs(ws: Workspace) -> None:
    training = "text,label\n" + "".join(
        f"{fruit} {fruit} fixture {i},{label}\n"
        for fruit, label in (("apple", "Category Alpha"), ("banana", "Category Beta"))
        for i in range(24)
    )
    ws.save("train.csv", training.encode())
    ws.save(
        "test.csv",
        b"text,label\napple apple fresh,Category Alpha\nbanana banana fresh,Category Beta\n",
    )
    ws.save("queue.txt", b"apple apple fixture\nbanana banana fixture\n")


@pytest.mark.parametrize(
    "tail",
    [
        {**_RUN, "op": "shell"},
        {**_RUN, "command": "touch executed"},
        {**_RUN, "source": "https://example.invalid/messages.csv"},
        {**_RUN, "source": "Knack Results/private.csv"},
        {**_RUN, "source": 42},
        {**_RUN, "source": "/queue.txt"},
        {**_RUN, "source": "./queue.txt"},
        {**_RUN, "source": "parent/../queue.txt"},
        {**_RUN, "source": ".private/queue.txt"},
        {**_RUN, "source": "queue.txt", "text_column": "word"},
        {**_RUN, "model": "fruit"},
        {**_RUN, "model": "fruit@latest"},
        {**_RUN, "model": "@future"},
        {**_RUN, "model": "@current", "id": "current"},
        {**_RUN, "id": "fit"},
        {**_RUN, "id": None},
        {**_BENCH, "models": "@fit"},
        {**_BENCH, "models": []},
        {**_BENCH, "models": ["@fit", "fruit"]},
        {**_BENCH, "source": "demo:history"},
        {**_BENCH, "source": "lesson:fruit"},
        {**_BENCH, "repeats": True},
        {**_BENCH, "repeats": 2.0},
        {**_BENCH, "repeats": 6},
        {**_ASSESS, "min_f1": True},
        {**_ASSESS, "min_f1": -0.1},
        {**_ASSESS, "review_scope": "../scope"},
        {**_TRAIN, "id": "later", "backend": []},
        {**_TRAIN, "id": "later", "epochs": 2},
        {**_TRAIN, "id": "later", "backend": "vision", "review_scope": "text-review"},
        {"op": "fine_tune", "model": "@fit", "source": "train.csv", "epochs": 0},
        {"op": "train", "source": "train.csv"},
        [],
    ],
)
def test_preflight_validates_every_step_before_doing_any_work(tmp_path, monkeypatch, tail):
    ws = Workspace(tmp_path.resolve())
    _plan(ws, _TRAIN, tail)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Invalid plans must not start training")

    monkeypatch.setattr(workflow, "fit_and_evaluate", unexpected)
    with pytest.raises(KnackError, match="Step 2:"):
        experiments.run(ws, "plan.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.json"]


@pytest.mark.parametrize(
    "raw",
    [
        b"print('this is not JSON')",
        b"\xff",
        b'{"format":"knack-run-v1","format":"knack-run-v1","steps":[]}',
        b'{"format":"knack-run-v1","steps":[{"op":"run","op":"assess"}]}',
        b'{"format":"knack-run-v1","steps":[{"op":"train","min_f1":NaN}]}',
        b'{"format":"knack-run-v1","steps":[{"op":"train","min_f1":Infinity}]}',
        b'{"format":"knack-run-v1","steps":[],"comment":"not a field"}',
        b'{"format":"knack-run-v1","steps":[]}',
        b'{"format":"knack-run-v1","steps":[' + b",".join([b"{}"] * 13) + b"]}",
        b" " * (64 * 1024 + 1),
    ],
)
def test_invalid_json_and_plan_shape(tmp_path, raw):
    ws = Workspace(tmp_path.resolve())
    ws.save("plan.json", raw)
    with pytest.raises(KnackError):
        experiments.run(ws, "plan.json")
    assert not (tmp_path / "Knack Results").exists()


def test_plan_must_be_a_top_level_visible_physical_json_file(tmp_path):
    ws = Workspace(tmp_path.resolve())
    raw = _plan(ws, _TRAIN)
    for path in ("inner/plan.json", ".secret.json", ".knack/plan.json", "Knack Results/plan.json"):
        ws.save(path, raw)
    (tmp_path / "symlink.json").symlink_to("plan.json")
    os.link(tmp_path / "plan.json", tmp_path / "hardlink.json")
    for name in (
        "inner/plan.json",
        "./plan.json",
        "../plan.json",
        str(tmp_path / "plan.json"),
        ".secret.json",
        ".knack/plan.json",
        "Knack Results/plan.json",
        "plan.txt",
        "symlink.json",
        "hardlink.json",
        "plan.json",
    ):
        with pytest.raises(KnackError):
            experiments.run(ws, name)
    assert not (tmp_path / ".knack/models").exists()


def _restart(root: Path, name: str) -> dict:
    # Start a fresh interpreter without the editable install or any site packages.
    program = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from knack.experiments import run
from knack.files import Workspace
print(json.dumps(run(Workspace(Path(sys.argv[2])), sys.argv[3])))
"""
    src = Path(__file__).resolve().parents[1] / "src"
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", "-c", program, str(src), str(root.resolve()), name],
            cwd=root,
            timeout=30,
        )
    )


def test_train_benchmark_assess_and_run_repeat_after_restart(tmp_path):
    ws = Workspace(tmp_path.resolve())
    _inputs(ws)
    code = "__import__('pathlib').Path('executed').touch()"
    raw = _plan(ws, {**_TRAIN, "task": code}, _BENCH, _ASSESS, _RUN)
    initial = {name: ws.load(name) for name in ("train.csv", "test.csv", "queue.txt", "plan.json")}
    first, second = (_restart(tmp_path, "plan.json") for _ in range(2))
    versions, artifacts = [], []
    for result in (first, second):
        assert result["status"] == "completed"
        assert result["spec_sha256"] == hashlib.sha256(raw).hexdigest()
        assert json.loads(ws.load(result["report"])) == result
        fit, bench, assess, batch = result["steps"]
        model = fit["result"]
        pin = f"fruit@{model['version']}"
        versions.append(pin)
        artifacts.append(ws.load(f"{model['folder']}/model.json"))
        assert bench["models_used"] == assess["models_used"] == batch["models_used"] == [pin]
        comparison = bench["result"]
        assert comparison["tested"] == 2
        assert comparison["repeats"] == 2
        assert comparison["models"][0]["macro_f1"] == 1
        assert comparison["models"][0]["version"] == model["version"]
        assert assess["result"]["test"]["macro_f1"] == 1
        assert batch["result"]["rows"] == 2 and batch["result"]["auto_sorted"] == 2
        assert b"apple apple fixture" in ws.load(batch["result"]["file"])
        summary = json.dumps(result)
        for private in (
            "Category Alpha",
            "Category Beta",
            "apple apple",
            "per_label",
            "mistakes",
            code,
        ):
            assert private not in summary
    assert first["report"] != second["report"]
    assert versions[0] != versions[1] and artifacts[0] == artifacts[1]
    assert not (tmp_path / "executed").exists()

    # Another run pins the older version even though a newer one is available.
    _plan(ws, {**_BENCH, "models": versions}, {**_RUN, "model": versions[0]}, name="replay.json")
    replay = _restart(tmp_path, "replay.json")
    assert replay["status"] == "completed"
    bench, batch = replay["steps"]
    assert bench["models_used"] == versions and batch["models_used"] == versions[:1]
    assert [m["macro_f1"] for m in bench["result"]["models"]] == [1, 1]
    assert batch["result"]["version"] == versions[0].split("@")[1]
    assert {name: ws.load(name) for name in initial} == initial


@pytest.mark.parametrize("op", ["assess", "benchmark"])
def test_stops_when_fresh_score_misses_target_and_preserves_outputs(tmp_path, op):
    ws = Workspace(tmp_path.resolve())
    _inputs(ws)
    ws.save(
        "wrong.csv",
        b"text,label\napple apple wrong,Category Beta\nbanana banana wrong,Category Alpha\n",
    )
    failed = {**(_ASSESS if op == "assess" else _BENCH), "source": "wrong.csv", "min_f1": 1}
    parent = workflow.fit_and_evaluate(ws, "fruit", "Sort fruit", "train.csv", backend="builtin")
    _plan(ws, _TRAIN, _RUN, failed, _RUN)
    result = experiments.run(ws, "plan.json")
    assert result["status"] == "stopped"
    saved, batch, missed = result["steps"]
    assert saved["status"] == batch["status"] == "completed"
    assert ws.load(batch["result"]["file"])
    assert ws.load(missed["result"]["report"])
    assert missed["status"] == "failed" and "Minimum macro F1 missed" in missed["reason"]
    assert json.loads(ws.load(result["report"])) == result
    assert len(list((tmp_path / "Knack Results").glob("fruit-*.csv"))) == 1
    assert saved["result"]["activation"] == "candidate"
    assert workflow.load_model(Workspace(tmp_path), "fruit")[0] == parent["version"]
    candidate, original = workflow.list_models(ws, "fruit")["models"]
    assert not candidate["active"] and original["active"]
    assert candidate["version"] == saved["result"]["version"]
    assert candidate["parent_version"] is None


@pytest.mark.parametrize("expected", ["target_missed", "more_labels_needed"])
def test_unsuccessful_fit_stops_even_when_workflow_returns_normally(tmp_path, expected):
    ws = Workspace(tmp_path.resolve())
    n = 50 if expected == "target_missed" else 2
    raw = "text,label\n" + "".join(f"shared words {i},{i % 2}\n" for i in range(n))
    ws.save("train.csv", raw.encode())
    _plan(ws, {**_TRAIN, "min_f1": 1}, _RUN)
    report = experiments.run(ws, "plan.json")
    assert report["status"] == "stopped"
    [failed] = report["steps"]
    assert failed["result"]["status"] == expected
    assert failed["status"] == "failed" and failed["reason"]
    assert not workflow.list_models(ws)["models"]


def test_missing_pinned_model_stops_and_records_attempted_version(tmp_path):
    ws = Workspace(tmp_path.resolve())
    _inputs(ws)
    pin = "fruit@20260101T000000000000Z-00000000"
    _plan(ws, _TRAIN, {**_RUN, "model": pin}, _RUN)
    report = experiments.run(ws, "plan.json")
    assert report["status"] == "stopped"
    saved, failed = report["steps"]
    assert failed["models_used"] == [pin]
    assert failed["status"] == "failed" and "Could not read" in failed["reason"]
    assert ws.load(f"{saved['result']['folder']}/model.json")


def test_fine_tune_resolves_parent_and_child_pins(tmp_path, monkeypatch):
    ws = Workspace(tmp_path.resolve())
    _inputs(ws)
    child = "20260101T000000000000Z-00000000"
    _plan(
        ws,
        _TRAIN,
        {"op": "fine_tune", "id": "tuned", "model": "@fit", "source": "test.csv"},
        {**_RUN, "model": "@tuned"},
    )

    def tune(workspace, *, name, source, version):
        assert workspace is ws and name == "fruit" and source == "test.csv"
        return {"status": "saved", "name": name, "version": child, "parent_version": version}

    def sort(workspace, *, name, source, version):
        assert workspace is ws and (name, source, version) == ("fruit", "queue.txt", child)
        return {"name": name, "version": version, "rows": 2, "needs_review": 1}

    monkeypatch.setattr(experiments.tuning, "fine_tune", tune)
    monkeypatch.setattr(workflow, "run_saved", sort)
    report = experiments.run(ws, "plan.json")
    assert report["status"] == "completed"
    fit, tuned, batch = report["steps"]
    assert tuned["result"]["parent_version"] == fit["result"]["version"]
    assert batch["models_used"] == [f"fruit@{child}"]
