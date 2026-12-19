"""Exercise the real CPU recipe with a tiny, disposable model, never Hub weights."""

import json
import math
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

import pytest
from vision_fixture import make_vision

from knack.errors import KnackError
from knack.vision_engine import VisionModel, _decode

pytestmark = pytest.mark.skipif(
    any(
        find_spec(module) is None
        for module in (
            "torch",
            "torchvision",
            "transformers",
            "peft",
            "safetensors",
            "PIL",
            "tokenizers",
        )
    ),
    reason="optional vision dependencies not installed",
)


def _image(color: str, fmt: str = "PNG", size: tuple[int, int] = (18, 23)) -> bytes:
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_vision(tmp_path_factory.mktemp("random-base"))


def test_real_lora_round_trip(base: Path) -> None:
    import torch
    from safetensors.torch import load

    task = "What color?"
    labels = ["red", "blue"]
    red, blue = _image("red"), _image("blue", "JPEG")
    model = VisionModel(base, task, labels)
    params = dict(model._model.named_parameters())
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in params.values())
    assert all(p.requires_grad == (".lora_" in name) for name, p in params.items())
    frozen = {name: p.detach().clone() for name, p in params.items() if not p.requires_grad}
    initial = load(model.export()["adapter_model.safetensors"])
    assert all(not t.count_nonzero() for name, t in initial.items() if ".lora_B." in name)
    before = model.predict(red)
    assert before != model.predict(blue)  # The image affects the actual forward pass.
    evidence = model.fit([(red, "red"), (blue, "blue")], epochs=2)
    assert evidence["examples"] == 2 and evidence["epochs"] == 2 and evidence["steps"] == 4
    assert math.isfinite(evidence["mean_loss"]) and evidence["mean_loss"] > 0
    assert 0 < evidence["trainable_parameters"] < evidence["total_parameters"]
    assert all(torch.equal(params[name], value) for name, value in frozen.items())
    assert "blue" not in json.dumps(evidence, allow_nan=False)

    adapter = model.export()
    assert set(adapter) == {"adapter_config.json", "adapter_model.safetensors"}
    assert json.loads(adapter["adapter_config.json"])["peft_type"] == "LORA"
    assert str(base).encode() not in adapter["adapter_config.json"]
    final = load(adapter["adapter_model.safetensors"])
    assert final.keys() == initial.keys()
    assert all(".text_model." in k and ".lora_" in k for k in final)
    assert sum(t.numel() for t in final.values()) == evidence["trainable_parameters"]
    assert all(torch.isfinite(t).all() for t in final.values())
    assert any(t.count_nonzero() for k, t in final.items() if ".lora_B." in k)
    reloaded = VisionModel(base, task, labels, adapter)
    assert model.predict(red) != before
    for image in (red, blue):
        result = model.predict(image)
        assert set(result) == {"label", "score"}
        assert result["label"] in labels and 0.5 <= result["score"] <= 1.0
        assert reloaded.predict(image) == result


def test_only_answer_choices_contribute_to_loss(base: Path) -> None:
    model = VisionModel(base, "What color?", ["red", "blue"])
    image = _image("red")
    result = model.predict(image)
    evidence = model.fit([(image, result["label"])])
    assert evidence["mean_loss"] == pytest.approx(-math.log(result["score"]))


def test_rejects_unsupported_base_and_pickle_only(tmp_path: Path) -> None:
    base = make_vision(tmp_path / "private-base")
    (base / "model.safetensors").rename(base / "pytorch_model.bin")
    with pytest.raises(KnackError) as error:
        VisionModel(base, "What color?", ["red", "blue"])
    assert "private-base" not in str(error.value)
    config = json.loads((base / "config.json").read_bytes())
    for invalid in ({"model_type": "smolvlm"}, {"auto_map": {"AutoModel": "custom.Model"}}):
        (base / "config.json").write_text(json.dumps({**config, **invalid}))
        with pytest.raises(KnackError, match="Idefics3"):
            VisionModel(base, "What color?", ["red", "blue"])


def test_rejects_modified_or_nonfinite_adapter(base: Path) -> None:
    from safetensors.torch import load, save

    labels = ["red", "blue"]
    adapter = VisionModel(base, "What color?", labels).export()
    key = "adapter_model.safetensors"
    tensors = load(adapter[key])
    name, tensor = next(iter(tensors.items()))
    wrong_shape = save({**tensors, name: tensor[:1]})
    tensor.fill_(float("nan"))
    for modified in (
        {},
        {**adapter, "adapter_config.json": b'{"target_modules":"private"}'},
        {**adapter, key: b"private"},
        {**adapter, key: wrong_shape},
        {**adapter, key: save(tensors)},
        {**adapter, key: save({"lm_head.weight": tensor})},
    ):
        with pytest.raises(KnackError) as error:
            VisionModel(base, "What color?", labels, modified)
        assert "private" not in str(error.value)


def test_rejects_bad_inputs_without_echo(base: Path) -> None:
    for labels in (["private"], ["private", "private"], ["<image>", "private"], list("ABCDEFGHI")):
        with pytest.raises(KnackError) as error:
            VisionModel(base, "What color?", labels)
        assert "private" not in str(error.value)
    with pytest.raises(KnackError):
        VisionModel(base, "private\nquestion", ["red", "blue"])
    model = VisionModel(base, "What color?", ["red", "blue"])
    for epochs in (0, 11, True):
        with pytest.raises(KnackError):
            model.fit([(_image("red"), "red")], epochs=epochs)
    with pytest.raises(KnackError):
        model.fit([])
    with pytest.raises(KnackError) as error:
        model.fit([(_image("red"), "private")])
    assert "private" not in str(error.value)
    with pytest.raises(KnackError) as error:
        model.predict(b"private")
    assert "private" not in str(error.value)


def test_decode_limits_and_orientation() -> None:
    from PIL import Image

    oriented = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("L", (2, 7)).save(oriented, format="JPEG", exif=exif)
    decoded = _decode(oriented.getvalue())
    assert decoded.mode == "RGB" and decoded.size == (7, 2)
    animated = BytesIO()
    Image.new("RGB", (8, 8)).save(
        animated, format="PNG", save_all=True, append_images=[Image.new("RGB", (8, 8), "red")]
    )
    for invalid in (
        b"",
        b"x" * (16 * 1024 * 1024 + 1),
        _image("red", "GIF"),
        _image("red", size=(1, 8193)),
        _image("red", size=(4001, 4000)),
        animated.getvalue(),
    ):
        with pytest.raises(KnackError):
            _decode(invalid)
