"""Controlled results test selection and gates. Real tiny fixtures test engine I/O, not quality."""

import json
from dataclasses import replace
from importlib.util import find_spec

import pytest
from laya_fixture import make_laya
from vision_fixture import make_vision

from knack import advanced, experiments, hf_models, recipes, tuning, workflow
from knack.errors import KnackError
from knack.files import Workspace, csv_bytes


def _ready(monkeypatch, *names):
    monkeypatch.setattr(
        hf_models,
        "catalog",
        lambda: {
            "engines": [
                {"name": key, "directory_configured": key in names, "dependencies_present": True}
                for key in hf_models.ENV
            ]
        },
    )


def test_default_is_a_policy_not_a_checkpoint(monkeypatch):
    _ready(monkeypatch)
    with pytest.raises(KnackError, match="No configured pretrained"):
        hf_models.select_text(2)
    for base, recipe in [("smolvlm", "smolvlm-text"), ("laya", "laya")]:
        _ready(monkeypatch, base)
        assert hf_models.select_text(3) == recipe
    _ready(monkeypatch, "smolvlm", "laya")
    with pytest.raises(KnackError, match="laya, smolvlm-text"):
        hf_models.select_text(2)
    assert hf_models.select_text(7) == "smolvlm-text"
    for classes, rows in [(9, 20), (2, 2001)]:
        with pytest.raises(KnackError):
            hf_models.select_text(classes, rows)


def _data(ws, prefix):
    rows = [[f"{label} {prefix} {i}", label] for label in ("apple", "pear") for i in range(10)]
    name = prefix + ".csv"
    ws.save(name, csv_bytes(["text", "label"], rows))
    return name


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    _data(ws, "first")
    calls, errors = [], []

    class Runtime:
        def __init__(self, config, base):
            self.rate = config.get("learning_rate")

        def fit(self, examples, epochs, parent):
            calls.append(("fit", parent, [x for x, _ in examples]))
            return {"adapter.safetensors": str(self.rate).encode()}, {"device": "cpu"}

        def predict(self, weights, items):
            calls.append(("predict", weights, items))
            if not items:
                return []
            mistakes = errors.pop(0)
            results = []
            for i, text in enumerate(items):
                label = text.split()[0]
                if i in mistakes:
                    label = "pear" if label == "apple" else "apple"
                results.append({"label": label, "review": False, "score": 0.97})
            return results

    spec = replace(recipes.recipe("laya"), runner=Runtime)
    monkeypatch.setattr(recipes, "ENGINES", {**recipes.ENGINES, spec.key: spec})
    monkeypatch.setattr(hf_models, "checkpoint", lambda name: (tmp_path, "pinned"))
    _ready(monkeypatch, "laya")
    return ws, calls, errors


def test_passing_base_has_no_optimizer_or_weights_and_can_be_continued(simulation, monkeypatch):
    ws, calls, errors = simulation
    errors.extend([[], []])
    ws.save(
        "plan.json",
        json.dumps(
            {
                "format": "knack-run-v1",
                "steps": [
                    {
                        "op": "train",
                        "id": "first",
                        "source": "first.csv",
                        "name": "fruit",
                        "task": "Which fruit?",
                    }
                ],
            }
        ).encode(),
    )
    experiments.run(ws, "plan.json")
    (saved,) = workflow.list_models(ws)["models"]
    assert not saved["active"] and saved["bytes"] == 0 and saved["recipe"] == "laya"
    assert [kind for kind, _, _ in calls] == ["predict", "predict"]
    parent = saved["version"]
    assert workflow._restore(ws, "fruit", parent)[2]["frozen"]
    workflow.use_version(ws, "fruit", parent)
    errors.extend([[], [0], [], [0], []])
    assert workflow.run_saved(ws, "fruit", "first.csv")["version"] == parent
    child = tuning.fine_tune(ws, "fruit", _data(ws, "new"))
    assert child["activation"] == "candidate" and child["parent_version"] == parent
    assert not workflow._restore(ws, "fruit", child["version"])[2]["frozen"]
    assert workflow.list_models(ws)["models"][0]["version"] == parent
    monkeypatch.setattr(hf_models, "checkpoint", lambda _: (None, "changed"))
    with pytest.raises(KnackError, match="base changed"):
        workflow.run_saved(ws, "fruit", "first.csv")


def test_hill_climb_keeps_best_and_uses_one_holdout(simulation, monkeypatch, tmp_path):
    ws, calls, errors = simulation
    _ready(monkeypatch, "laya", "smolvlm")
    with pytest.raises(KnackError, match="Several pretrained"):
        workflow.fit_and_evaluate(ws, "fruit", "Which?", "first.csv")
    assert not calls
    # Four validation examples. A worse second update must not become the third's parent.
    errors.extend([[0, 2], [0], [0, 2], [], [0], []])
    result = workflow.fit_and_evaluate(ws, "fruit", "Which?", "first.csv", backend="laya")
    assert result["activation"] == "candidate" and result["search"]["best_step"] == 3
    assert [t["accepted"] for t in result["search"]["trials"]] == [True, False, True]
    assert result["comparison"]["holdout"]["after"]["auto_errors"] == 0
    fits = [call for call in calls if call[0] == "fit"]
    assert fits[0][1] is None and fits[1][1] == fits[2][1] == {"adapter.safetensors": b"0.0004"}
    train, val, holdout = map(set, [fits[0][2], calls[0][2], calls[-1][2]])
    assert len(train | val | holdout) == 20
    assert all(set(x[2]) == train for x in fits)
    assert [set(x[2]) for x in calls if x[0] == "predict"] == [val] * 4 + [holdout] * 2
    assert not errors
    # A missing adapter is not a prompt-only model, even if its receipt lost the key.
    receipt = f"{workflow.REGISTRY}/fruit/{result['version']}/receipt.json"
    record = json.loads(ws.load(receipt))
    del record["files"]["adapter.safetensors"]
    (tmp_path / receipt).write_text(json.dumps(record))
    with pytest.raises(KnackError, match="Incomplete pretrained"):
        workflow.run_saved(ws, "fruit", "first.csv", result["version"])


@pytest.mark.parametrize("miss", ["plateau", "holdout", "frozen_holdout"])
def test_failure_never_retries_the_test_or_saves_weights(simulation, miss):
    ws, calls, errors = simulation
    errors.extend(
        {"plateau": [[0], [0], [0, 1]], "holdout": [[0], [], [], [0]], "frozen_holdout": [[], [0]]}[
            miss
        ]
    )
    result = workflow.fit_and_evaluate(ws, "fruit", "Which?", "first.csv")
    assert result["status"] == "target_missed" and not workflow.list_models(ws)["models"]
    assert ("test" in result) == (miss != "plateau")
    assert (
        sum(x[0] == "fit" for x in calls) == {"plateau": 2, "holdout": 1, "frozen_holdout": 0}[miss]
    )
    assert not errors


@pytest.mark.skipif(find_spec("torch") is None, reason="optional torch")
def test_device_preference(monkeypatch):
    import torch

    monkeypatch.delenv("KNACK_TRAIN_DEVICE", raising=False)
    for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
        monkeypatch.setattr(torch.cuda, "is_available", lambda yes=cuda: yes)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda yes=mps: yes)
        assert recipes.training_device() == expected
    monkeypatch.setenv("KNACK_TRAIN_DEVICE", "mps")
    with pytest.raises(KnackError, match="KNACK_TRAIN_DEVICE"):
        recipes.training_device()
    monkeypatch.setenv("KNACK_TRAIN_DEVICE", "cpu")
    assert recipes.training_device() == "cpu"


@pytest.mark.parametrize("backend", ["laya", "smolvlm-text"])
def test_real_adapters_reload_continue_and_reject_corruption(tmp_path, monkeypatch, backend):
    if find_spec("laya" if backend == "laya" else "peft") is None:
        pytest.skip("optional runtime")
    import torch
    from safetensors.torch import load, save

    spec = recipes.recipe(backend)
    if backend == "laya":
        base = make_laya(tmp_path / "model", modern=True)
        examples = [("invoice", "billing"), ("delivery", "shipping")]
    else:
        base = make_vision(tmp_path / "model")
        examples = [("blue <image>", "blue"), ("red", "red")]
    monkeypatch.setenv(hf_models.ENV[spec.base], str(base))
    config = {"task": "Choose a category", "labels": [y for _, y in examples]}
    runtime = advanced.bind(spec, config, new=True)
    inputs = [x for x, _ in examples]
    before = runtime.predict(None, inputs)
    adapter, stats = runtime.fit(examples, 1, None)
    assert stats["device"] == recipes.training_device()
    assert set(adapter) == set(spec.files)
    key = next(k for k in spec.files if k.endswith(".safetensors"))
    params = load(adapter[key])
    assert params and all(torch.isfinite(t).all() for t in params.values())
    assert all(k.endswith((".a", ".b")) if backend == "laya" else "lora_" in k for k in params)
    reloaded = advanced.bind(spec, config)
    assert before == reloaded.predict({}, inputs)
    assert reloaded.predict(adapter, inputs) == runtime.predict(adapter, inputs)
    child, _ = reloaded.fit(examples, 1, adapter)
    updated = load(child[key])
    assert any(not torch.equal(v, updated[k]) for k, v in params.items())
    assert hf_models.checkpoint(spec.base)[1] == config["base_sha256"]
    next(iter(params.values())).fill_(float("nan"))
    with pytest.raises(KnackError):
        advanced.decide(backend, {**adapter, key: save(params)}, config, advanced.Batch([]), [])
