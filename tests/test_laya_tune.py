import json
import math
from importlib.util import find_spec

import pytest

from knack.errors import KnackError
from knack.laya_engine import fine_tune, predict_batch, train

_LABELS = ["Orchard", "Workshop"]
_ROW = ("ratchet forêt", "Workshop")
_MESSAGES = ["apple tree fruit", "drill hammer tool", _ROW[0]]


@pytest.fixture(scope="module")
def checkpoint():
    if find_spec("laya") is None:
        pytest.skip("Optional Laya runtime missing")
    rows = [
        (f"{words} number {i}", label)
        for label, words in zip(_LABELS, _MESSAGES[:2], strict=True)
        for i in range(20)
    ]
    return train(rows, _LABELS)[0]


def test_resume_updates_old_weights_and_keeps_token_ids(checkpoint, capsys):
    import torch
    from safetensors.torch import load, save

    tensor_file = "model.safetensors"
    vocab_file = "tokenizer/tokenizer.json"
    original_weights = load(checkpoint[tensor_file])
    # Laya's choice loss doesn't update the action head. A distinguishable input
    # value there must survive, which a scratch fit with the same seed cannot do.
    untouched = "act_head.0.weight"
    original_weights[untouched][0, 0] = 0.375
    files = checkpoint | {tensor_file: save(original_weights)}
    original_files = files.copy()
    torch_rng = torch.random.get_rng_state()
    prior = predict_batch(files, _LABELS, _MESSAGES)
    assert [row["label"] for row in prior[:2]] == _LABELS
    assert not any(row["review"] for row in prior[:2])
    assert prior[-1]["review"]

    rows = [(f"{_ROW[0]} {i}", _ROW[1]) for i in range(12)]
    tuned, stats = fine_tune(files, _LABELS[::-1], rows)
    assert files == original_files
    assert set(tuned) == set(files)
    assert tuned["rl_agent_config.json"] == files["rl_agent_config.json"]
    assert set(stats) == {
        "seed",
        "epochs",
        "train_rows",
        "vocab_size",
        "vocab_added",
        "model_parameters",
        "options_distinct",
        "loss_by_epoch",
        "elapsed_seconds",
    }
    assert stats["epochs"] == len(stats["loss_by_epoch"]) == 4
    assert stats["train_rows"] == len(rows)
    assert stats["options_distinct"] == 2
    assert all(math.isfinite(loss) and loss >= 0 for loss in stats["loss_by_epoch"])

    vocab = json.loads(files[vocab_file])["model"]["vocab"]
    expanded = json.loads(tuned[vocab_file])["model"]["vocab"]
    assert len(expanded) == stats["vocab_size"]
    assert {key: expanded[key] for key in vocab} == vocab
    assert {key: expanded[key] for key in expanded.keys() - vocab.keys()} == {
        "foret": len(vocab),
        "ratchet": len(vocab) + 1,
    }
    assert stats["vocab_added"] == 2

    weights = load(tuned[tensor_file])
    embedding = "encoder.embeddings.word_embeddings.weight"
    assert torch.equal(weights[untouched], original_weights[untouched])
    assert not torch.equal(weights[embedding][: len(vocab)], original_weights[embedding])
    assert not torch.equal(weights["scorer.1.weight"], original_weights["scorer.1.weight"])
    predictions = predict_batch(tuned, _LABELS, _MESSAGES)
    assert [(p["label"], p["review"]) for p in predictions] == [
        ("Orchard", False),
        ("Workshop", False),
        ("Workshop", False),
    ]
    assert predict_batch(files, _LABELS, _MESSAGES) == prior
    assert torch.equal(torch_rng, torch.random.get_rng_state())
    assert capsys.readouterr() == ("", "")

    repeated, stats = fine_tune(tuned, _LABELS, [_ROW], epochs=1)
    assert stats["epochs"] == stats["train_rows"] == 1
    assert stats["vocab_added"] == 0
    assert repeated[tensor_file] != tuned[tensor_file]
    assert predict_batch(repeated, _LABELS, [_ROW[0]])[0]["label"] == _ROW[1]


@pytest.mark.parametrize("epochs", [0, 11, True, 1.0])
def test_epoch_bounds(epochs):
    with pytest.raises(KnackError, match="1 to 10 whole epochs"):
        fine_tune(_empty_files(), _LABELS, [_ROW], epochs=epochs)


def _empty_files():
    # The public API rejects invalid example inputs before starting a worker.
    return dict.fromkeys(
        [
            "model.safetensors",
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ],
        b"",
    )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "1 to 2000"),
        ([_ROW] * 2001, "1 to 2000"),
        ([(_ROW[0], "other")], "declared category"),
        ([(_ROW[0], "")], "declared category"),
        ([("   ", _ROW[1])], "nonblank"),
        ([(_ROW[0],)], "nonblank"),
        ([(False, _ROW[1])], "nonblank"),
        ([("⚒️!!!", _ROW[1])], "usable word"),
        ([("ratchet \ud800", _ROW[1])], "valid Unicode"),
    ],
)
def test_row_validation(rows, message):
    with pytest.raises(KnackError, match=message):
        fine_tune(_empty_files(), _LABELS, rows)


def test_tune_rejects_wrong_paths_and_non_bytes():
    for files in [{"../model.safetensors": b""}, _empty_files() | {"model.safetensors": "oops"}]:
        with pytest.raises(KnackError, match="Invalid or incompatible"):
            fine_tune(files, _LABELS, [_ROW])


@pytest.mark.parametrize(
    ("name", "patch"),
    [
        ("rl_agent_config.json", {"encoder": "other/checkpoint"}),
        ("encoder/config.json", {"auto_map": {"AutoConfig": "external/repo--CustomConfig"}}),
        ("tokenizer/tokenizer_config.json", {"tokenizer_file": "../elsewhere"}),
        ("tokenizer/tokenizer.json", {"decoder": {"type": "ByteLevel"}}),
        ("model.safetensors", None),
    ],
)
def test_tune_rejects_malformed_checkpoint(checkpoint, name, patch):
    forged = json.dumps(json.loads(checkpoint[name]) | patch).encode() if patch else b"invalid"
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        fine_tune(checkpoint | {name: forged}, _LABELS, [_ROW])


def test_tune_rejects_category_changes_and_unencodable_words(checkpoint):
    with pytest.raises(KnackError, match="Invalid or incompatible"):
        fine_tune(checkpoint, ["Garage", "Workshop"], [_ROW])
    with pytest.raises(KnackError, match="usable word"):
        fine_tune(checkpoint, _LABELS, [("a" * 101, _ROW[1])])
