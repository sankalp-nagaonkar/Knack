from importlib.util import find_spec
from pathlib import Path
from shutil import copytree

import pytest
from laya_fixture import MAX_LEN, make_laya


def test_laya_checkpoint_predict_batch_and_reload(tmp_path: Path) -> None:
    if find_spec("laya") is None:
        pytest.skip("optional Laya package is not installed")
    from laya import Agent

    path = make_laya(tmp_path / "checkpoint")
    criteria = {
        "Billing": "Invoice payment",
        "Shipping": "Order delivery",
        "Other": "Anything else",
    }
    questions = {
        "category": {"type": "choice", "instructions": "Choose a category", "criteria": criteria}
    }
    states = ["My invoice arrived.", " ".join(["order"] * (2 * MAX_LEN)), "💡 Lamp!"]

    agent = Agent(str(path), device="cpu", backend="eager")
    results = agent.predict_batch(states, questions)
    assert len(results) == len(states)
    for result in results:
        assert set(result["answers"]) == {"category"}
        answer = result["answers"]["category"]
        assert answer["type"] == "choice"
        assert answer["choice"] in criteria
        probabilities = answer["probabilities"]
        assert set(probabilities) == set(criteria)
        assert all(0 <= value <= 1 for value in probabilities.values())
        # Laya rounds each probability independently to four decimal places.
        assert sum(probabilities.values()) == pytest.approx(1, abs=0.00015)
        usage = result["usage"]
        assert 0 < usage["input_tokens"] <= MAX_LEN
        assert usage["output_tokens"] == 0
        assert usage["state_tokens"] > 0

    short, long, other = (result["usage"] for result in results)
    for usage in (short, other):
        assert usage["truncated"] is False
        assert usage["state_tokens_dropped"] == 0
        assert usage["truncated_questions"] == []
        assert usage["input_tokens"] < MAX_LEN
    assert long["truncated"] is True
    assert 0 < long["state_tokens_dropped"] < long["state_tokens"]
    assert long["truncated_questions"] == ["category"]
    assert long["input_tokens"] == MAX_LEN

    # A new path also avoids Laya's in-process tokenizer cache for the original path.
    reloaded = Agent(str(copytree(path, tmp_path / "reloaded")), device="cpu", backend="eager")
    assert reloaded.predict_batch(states, questions) == results
