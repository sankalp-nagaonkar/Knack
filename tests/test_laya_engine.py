import csv
import json
from importlib.util import find_spec
from pathlib import Path

import pytest

from knack.errors import KnackError
from knack.laya_engine import _decision, predict_batch, train
from knack.learning import _prepare, _split

requires_laya = pytest.mark.skipif(
    find_spec("laya") is None, reason="Optional Laya runtime missing"
)


def test_invalid_backend_inputs():
    with pytest.raises(KnackError, match="2 to 6"):
        train([], ["same", "same"])
    with pytest.raises(KnackError, match="every Laya category"):
        train([("only one label", "A")], ["A", "B"])
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        predict_batch({"../model.safetensors": b""}, ["A", "B"], ["hello"])


@pytest.mark.parametrize(
    ("probs", "usage", "expected"),
    [
        ({"first": 0.91, "second": 0.09}, {"truncated": False}, False),
        ({"first": 0.66, "second": 0.34}, {"truncated": False}, True),
        ({"first": 0.91, "second": 0.09}, {"truncated": False, "options": {"intent": {}}}, True),
    ],
)
def test_review_policy(probs, usage, expected):
    result = {"answers": {"intent": {"choice": "first", "probabilities": probs}}, "usage": usage}
    assert _decision(result, {"first": "A", "second": "B"}, [5], {1}) == {
        "label": "A",
        "score": probs["first"],
        "review": expected,
    }


@requires_laya
def test_demo_fixed_recipe_and_real_reload(capsys):
    import random

    import torch

    history = Path(__file__).parents[1] / "src/knack/samples/history.csv"
    with history.open(encoding="utf-8", newline="") as stream:
        grouped, _ = _prepare([(row["text"], row["label"]) for row in csv.DictReader(stream)])
    partition, validation, _ = _split(grouped)
    label_names = ["PIN", "Refund", "Delivery"]
    torch_rng, python_rng = torch.random.get_rng_state(), random.getstate()
    files, stats = train(partition, label_names)
    assert set(files) == {
        "model.safetensors",
        "rl_agent_config.json",
        "encoder/config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    }
    assert stats["train_rows"] == 269
    assert stats["vocab_size"] == 367
    assert stats["model_parameters"] == 47202
    assert stats["seed"] == 24
    assert len(stats["loss_by_epoch"]) == stats["epochs"] == 20
    assert stats["options_distinct"] == 3
    tokenizer = json.loads(files["tokenizer/tokenizer.json"])
    assert set(tokenizer["model"]["vocab"]) == {
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
    } | {word for text, _ in partition for word in text.split()}

    states = [text for text, _ in validation] + ["zqxv xyzzy", "pin " * 100, " "]
    results = predict_batch(files, label_names, states)
    assert len(results) == len(states)
    assert [result["label"] for result in results[: len(validation)]] == [
        label for _, label in validation
    ]
    for result in results:
        assert result.keys() == {"label", "score", "review"}
        assert isinstance(result["score"], float) and 0 <= result["score"] <= 1
        assert isinstance(result["review"], bool)
    assert all(result["review"] for result in results[-3:])
    examples = ["How can I change my PIN?", "how can i change my pin"]
    reloaded = predict_batch(files, sorted(label_names), examples)
    assert reloaded[0] == reloaded[1]
    assert reloaded[0]["label"] == "PIN"
    assert not reloaded[0]["review"]
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert python_rng == random.getstate()
    assert capsys.readouterr() == ("", "")


@requires_laya
def test_custom_labels_and_checkpoint_rejection():
    labels = ["Orchard", "Workshop"]
    examples = [
        (f"{words} number {i}", label)
        for label, words in zip(labels, ["apple tree fruit", "drill hammer tool"], strict=True)
        for i in range(20)
    ]
    files, stats = train(examples, labels)
    assert stats["options_distinct"] == 2  # Both labels are deliberately absent from vocabulary.
    tokenizer = json.loads(files["tokenizer/tokenizer.json"])
    assert "orchard" not in tokenizer["model"]["vocab"]
    predictions = predict_batch(
        files, labels, ["apple tree fruit number 1", "drill hammer tool number 1"]
    )
    assert [prediction["label"] for prediction in predictions] == labels
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        predict_batch(files, ["Orchard", "Garage"], ["apple fruit"])
    encoder = json.loads(files["encoder/config.json"])
    encoder["auto_map"] = {"AutoConfig": "external/repo--CustomConfig"}
    forged = files | {"encoder/config.json": json.dumps(encoder).encode()}
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        predict_batch(forged, labels, ["apple fruit"])
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        predict_batch(files | {"model.safetensors": b"invalid"}, labels, ["apple fruit"])


@requires_laya
def test_six_non_demo_labels():
    labels = "apple banana cherry grape orange peach".split()
    examples = [
        (f"{label} {label} fruit variety {i}", label) for label in labels for i in range(24)
    ]
    files, stats = train(examples, labels)
    assert stats["options_distinct"] == 6
    predictions = predict_batch(
        files, labels, [f"{label} {label} fruit variety 1" for label in labels]
    )
    assert [prediction["label"] for prediction in predictions] == labels
