"""Harness contract. This controlled runner isn't evidence about a pretrained model."""

import json
from typing import get_args

import pytest

from knack import benchmark, experiments, hf_models, recipes, tuning, workflow
from knack.errors import KnackError
from knack.files import Workspace, csv_bytes


def _data(ws, name, n):
    rows = [
        [f"{fruit.upper()}! {name} {i}?", fruit] for i in range(n) for fruit in ("pear", "apple")
    ]
    ws.save(name + ".csv", csv_bytes(["text", "label"], rows))
    return name + ".csv"


def test_catalog_and_client_choices_share_one_registry():
    catalog = hf_models.catalog()
    assert get_args(workflow.Backend) == recipes.BACKENDS
    assert tuple(catalog["compact"]) == recipes.COMPACT
    assert [row["backend"] for row in catalog["training"]] == list(recipes.ENGINES)
    assert all(row["base"] in {None, *hf_models.ENV} for row in catalog["training"])
    with pytest.raises(TypeError):
        recipes.ENGINES["user-plugin"] = None
    for backend in ("whatever", "text", "../module", "knack.recipes:_Vision"):
        with pytest.raises(KnackError):
            recipes.validate_training(backend, 1)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    calls = []

    class Pilot:
        def __init__(self, config, base):
            assert base == tmp_path
            self.labels = config["labels"]
            self.used = False

        def fit(self, examples, epochs, parent):
            calls.append(("fit", [x for x, _ in examples]))
            self.used = True
            assert epochs == 1
            return {"delta.safetensors": (parent or {}).get("delta.safetensors", b"") + b"!"}, {}

        def predict(self, weights, items):
            # Evaluation must use a newly constructed runtime, not the trainer.
            assert not self.used
            calls.append(((weights or {}).get("delta.safetensors"), items))
            return [
                {"label": x.split("!")[0].lower(), "score": 0.9, "review": False} for x in items
            ]

    spec = recipes.Recipe(
        "pilot",
        "example-encoder",
        "lora",
        Pilot,
        ("delta.safetensors",),
        60,
        2,
        base="example",
        update_epochs=1,
        compare_base=True,
    )
    monkeypatch.setattr(recipes, "ENGINES", {**recipes.ENGINES, "pilot": spec})
    monkeypatch.setattr(recipes, "BACKENDS", (*recipes.BACKENDS, "pilot"))
    monkeypatch.setitem(hf_models.ENV, "example", "KNACK_EXAMPLE_DIR")
    monkeypatch.setattr(hf_models, "checkpoint", lambda _: (tmp_path, "pinned"))
    return ws, calls, spec


def test_new_recipe_through_full_lifecycle_without_workflow_branches(pilot, monkeypatch):
    ws, calls, spec = pilot
    first = workflow.fit_and_evaluate(
        ws, "food", "Which fruit?", _data(ws, "first", 10), backend="pilot"
    )
    assert first["activation"] == "candidate" and first["reference"] == "frozen_base"
    assert [method for method, _ in calls] == [None, "fit", b"!", None, b"!"]
    assert calls[0][1] == calls[2][1] and calls[3][1] == calls[4][1]
    assert len({x for _, xs in calls[:4] for x in xs if x.endswith("?")}) == 20
    assert len(calls[1][1]) == 12
    assert not workflow.list_models(ws)["models"][0]["active"]
    card = json.loads(ws.load(first["report"]))
    assert card["training_recipe"] == spec.describe() and card["base_sha256"] == "pinned"
    parent = first["version"]
    workflow.use_version(ws, "food", parent)
    child = tuning.fine_tune(ws, "food", _data(ws, "next", 10))
    assert child["reference"] == "parent" and child["parent_version"] == parent
    assert child["activation"] == "candidate"
    assert [method for method, _ in calls[-5:]] == [b"!", "fit", b"!!", b"!", b"!!"]
    other = _data(ws, "fresh", 3)
    assert workflow.assess_saved(ws, "food", other, child["version"])["reference"] == "frozen_base"
    assert workflow.run_saved(ws, "food", other)["version"] == parent
    summary = benchmark.compare(ws, other, ["food", "food@" + child["version"]])
    assert summary["tested"] == 6 and [m["model_bytes"] for m in summary["models"]] == [1, 2]
    with pytest.raises(KnackError, match="at most 60"):
        benchmark.compare(ws, _data(ws, "big", 31), ["food"])
    monkeypatch.setattr(hf_models, "checkpoint", lambda _: (ws, "different"))
    with pytest.raises(KnackError, match="base changed"):
        workflow.use_version(ws, "food", child["version"])
    with pytest.raises(KnackError, match="base changed"):
        workflow.run_saved(ws, "food", other)
    assert workflow.list_models(ws)["models"][0]["version"] == parent


@pytest.mark.parametrize("fault", ["incomplete", "invalid", "worse"])
def test_bad_runtime_cannot_publish_or_touch_holdout(pilot, monkeypatch, fault):
    ws, calls, spec = pilot
    source = _data(ws, "first", 10)
    original = spec.runner.predict

    def predict(self, weights, items):
        result = original(self, weights, items)
        if weights:
            if fault == "invalid":
                result[0]["score"] = float("nan")
            else:
                result[0]["label"] = "apple" if result[0]["label"] == "pear" else "pear"
        return result

    if fault == "incomplete":
        monkeypatch.setattr(spec.runner, "fit", lambda *args: ({"unexpected": b"x"}, {}))
    else:
        monkeypatch.setattr(spec.runner, "predict", predict)

    def fit():
        return workflow.fit_and_evaluate(ws, "food", "Which?", source, backend="pilot", min_f1=0.0)

    if fault == "worse":
        result = fit()
        assert result["status"] == "target_missed" and "reduced macro F1" in result["reason"]
        assert list(result["comparison"]) == ["validation"]
    else:
        with pytest.raises(KnackError):
            fit()
    assert len(calls) <= 3
    assert workflow.list_models(ws)["models"] == []


def test_plan_uses_recipe_bounds_before_running_any_step(pilot):
    ws, calls, _ = pilot
    step = {
        "id": "one",
        "op": "train",
        "name": "food",
        "task": "Which?",
        "source": _data(ws, "items", 10),
        "backend": "pilot",
    }
    ws.save(
        "plan.json",
        json.dumps(
            {"format": "knack-run-v1", "steps": [step, {**step, "id": "two", "epochs": 2}]}
        ).encode(),
    )
    with pytest.raises(KnackError, match="Step 2"):
        experiments.run(ws, "plan.json")
    assert calls == []


def test_old_models_cannot_change_recipe_by_reinterpreting_their_config():
    spec = recipes.recipe("system1")
    spec.check_config({"labels": ["a", "b"], "task": "old"})
    for config in (
        {"recipe": "vision", "recipe_revision": 1},
        {"recipe_revision": 1},
        {"recipe": "system1", "recipe_revision": 100},
    ):
        with pytest.raises(KnackError, match="recipe version"):
            spec.check_config(config)
