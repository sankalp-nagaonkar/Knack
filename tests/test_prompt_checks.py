"""Compare exact frozen prompt versions without treating their guesses as labels."""

import json

import pytest

from knack import experiments, sources, system_one
from knack.errors import KnackError
from knack.files import Workspace


def test_pin_old_prompt_and_record_fingerprints(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    ws.save("checked.csv", b"message,label\nalpha,Left\nbeta,Right\n")
    monkeypatch.setattr(system_one.hf_models, "checkpoint", lambda engine: (tmp_path, "a" * 64))

    def score(base, task, criteria, messages):
        return [
            {
                "choice": "Left" if task == "secret-one" or x == "alpha" else "Right",
                "probability": 0.99,
                "gap": 0.95,
                "truncated": task == "secret-two",
            }
            for x in messages
        ]

    monkeypatch.setattr(system_one, "_score", score)
    versions = []
    for task in ("secret-one", "secret-two"):
        created = system_one.decide(
            ws, "routes", "checked.csv", task, {"Left": "go left", "Right": "go right"}
        )
        versions.append(created["version"])
    listing = system_one.list_decisions(ws, "routes")
    assert [x["version"] for x in listing["decisions"]] == versions[::-1]
    assert "secret" not in json.dumps(listing) and "Right" not in json.dumps(listing)
    assert system_one.list_decisions(ws)["decisions"] == listing["decisions"][:1]
    with pytest.raises(KnackError, match="not both"):
        system_one.decide(
            ws, "routes", "checked.csv", "New", {"Left": "L", "Right": "R"}, version=versions[0]
        )
    steps = [
        {"op": "evaluate_prompt", "source": "checked.csv", "model": "routes@" + v} for v in versions
    ]

    def run(name, steps):
        ws.save(name, sources.encode({"format": "knack-run-v1", "steps": steps}))
        return experiments.run(ws, name)

    combined = run("check.json", steps)
    assert combined["status"] == "completed" and "Right" not in json.dumps(combined)
    a, b = [json.loads(ws.load(s["result"]["report"])) for s in combined["steps"]]
    assert a["test"]["accuracy"] == 0.5 and b["test"]["accuracy"] == 1
    assert a["prompt_sha256"] != b["prompt_sha256"]
    assert a["input_fingerprint"] == b["input_fingerprint"] and a["checkpoint"] == b["checkpoint"]
    for i, gate in enumerate(({"max_auto_errors": 0}, {"max_review_rate": 0.9})):
        report = run(f"gate{i}.json", [steps[i] | gate, steps[0]])
        assert report["status"] == "stopped" and len(report["steps"]) == 1
    assert len(system_one.list_decisions(ws, "routes")["decisions"]) == 2
    original = tmp_path / ".knack/decisions/routes" / versions[0] / "task.json"
    original.write_text(original.read_text().replace("secret-one", "edited"))
    with pytest.raises(KnackError, match="prompt changed"):
        system_one.decide(ws, "routes", "checked.csv", version=versions[0])


@pytest.mark.parametrize(
    "gate", [{"max_review_rate": 1.1}, {"max_auto_errors": True}, {"max_auto_errors": -1}]
)
def test_invalid_threshold_stops_before_any_fitting(tmp_path, gate):
    ws = Workspace(tmp_path)
    ws.save(
        "bad.json",
        sources.encode(
            {
                "format": "knack-run-v1",
                "steps": [
                    {
                        "op": "train",
                        "id": "first",
                        "source": "demo:history",
                        "task": "Trial",
                        "name": "trial",
                    },
                    {"op": "assess", "source": "test.csv", "model": "@first", **gate},
                ],
            }
        ),
    )
    with pytest.raises(KnackError, match="Step 2"):
        experiments.run(ws, "bad.json")
    assert not ws.children(".knack/models")
