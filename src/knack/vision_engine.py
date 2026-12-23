"""Offline, fixed-choice image or text classification with SmolVLM and LoRA."""

from __future__ import annotations

import json
import random
import warnings
from contextlib import contextmanager
from io import BytesIO
from typing import TYPE_CHECKING

from .errors import KnackError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from PIL.Image import Image
    from torch import Tensor

_LORA = {
    "r": 4,
    "lora_alpha": 8,
    "target_modules": r"model\.text_model\.layers\.\d+\.self_attn\.[qv]_proj",
}
_CONFIG = json.dumps({"peft_type": "LORA", **_LORA}, sort_keys=True).encode()
_CONFIG_NAME = "adapter_config.json"
_WEIGHTS_NAME = "adapter_model.safetensors"
_LR = 0.0002
_LETTERS = "ABCDEFGH"


@contextmanager
def _guard(message: str) -> Iterator[None]:
    """Library errors can include local paths, tokens and user data."""
    try:
        yield
    except KnackError:
        raise
    except ImportError:
        raise KnackError("Install the optional vision dependencies to use this recipe.") from None
    except Exception:
        raise KnackError(message) from None


def _decode(image: bytes) -> Image:
    """Decode only bounded still images; use the same visible orientation for dedup and fit."""
    error = "Use a still PNG or JPEG up to 16 MiB, 16 million pixels and 8192 pixels per side."
    if not isinstance(image, bytes) or not 0 < len(image) <= 16 * 1024 * 1024:
        raise KnackError(error)
    with _guard(error), warnings.catch_warnings():
        from PIL import Image, ImageOps

        warnings.simplefilter("error")
        with Image.open(BytesIO(image), formats=("PNG", "JPEG")) as source:
            if (
                source.format not in ("PNG", "JPEG")
                or max(source.size) > 8192
                or source.width * source.height > 16_000_000
                or getattr(source, "n_frames", 1) != 1
            ):
                raise KnackError(error)
            return ImageOps.exif_transpose(source).convert("RGB")


def _prompt(task: str, labels: list[str]) -> str:
    def plain(text: str, limit: int) -> bool:
        return (
            isinstance(text, str)
            and 0 < len(text) <= limit
            and text.isprintable()
            and bool(text.strip())
            and "<" not in text
        )

    if not (
        plain(task, 512)
        and isinstance(labels, list)
        and 2 <= len(labels) <= 8
        and all(plain(label, 128) for label in labels)
        and len(set(labels)) == len(labels)
    ):
        raise KnackError("Use a short plain question and two to eight distinct plain categories.")
    choices = "\n".join(
        f"{letter}. {label}" for letter, label in zip(_LETTERS, labels, strict=False)
    )
    # Fixed SmolVLM chat format: never execute a template from the checkpoint.
    return (
        f"<|im_start|>User:<image>{task}\n{choices}\n"
        "Answer with just the letter.<end_of_utterance>\nAssistant:"
    )


class VisionModel:
    """The caller authenticates the local base and binds the ordered options to the adapter."""

    def __init__(
        self,
        base: Path,
        task: str,
        labels: list[str],
        adapter: dict[str, bytes] | None = None,
        *,
        frozen: bool = False,
        text_only: bool = False,
    ) -> None:
        if frozen and adapter is not None:
            raise KnackError("Use the frozen base or a saved adapter, not both.")
        self._frozen = frozen
        self._prompt = _prompt(task, labels)
        self._text_only = text_only
        self._device = "cpu"
        self._labels = tuple(labels)
        with _guard("Check the local SmolVLM-256M-Instruct checkpoint and vision dependencies."):
            import torch
            from peft import LoraConfig, get_peft_model
            from safetensors.torch import load_file
            from transformers import (
                Idefics3Config,
                Idefics3ForConditionalGeneration,
                Idefics3ImageProcessor,
                Idefics3Processor,
                TokenizersBackend,
            )

            raw = json.loads((base / "config.json").read_bytes())
            if (
                raw["model_type"] != "idefics3"
                or raw["architectures"] != ["Idefics3ForConditionalGeneration"]
                or raw["text_config"]["model_type"] != "llama"
                or raw["vision_config"]["model_type"] not in ("idefics3", "idefics3_vision")
                or any(
                    "auto_map" in part for part in (raw, raw["text_config"], raw["vision_config"])
                )
            ):
                raise KnackError("Use the supported Idefics3 SmolVLM checkpoint.")
            config = Idefics3Config.from_dict(raw)
            vision = config.vision_config
            edge = vision.image_size
            if not 0 < edge <= 512 or edge % (vision.patch_size * config.scale_factor):
                raise KnackError("Check the SmolVLM vision configuration.")
            tokenizer = TokenizersBackend(tokenizer_file=str(base / "tokenizer.json"))
            self._processor = Idefics3Processor(
                Idefics3ImageProcessor(
                    do_image_splitting=False, do_resize=False, max_image_size={"longest_edge": edge}
                ),
                tokenizer,
                image_seq_len=(edge // vision.patch_size // config.scale_factor) ** 2,
            )
            answers = [
                tokenizer.encode(" " + c, add_special_tokens=False) for c in _LETTERS[: len(labels)]
            ]
            if (
                self._processor.image_token_id != config.image_token_id
                or any(len(ids) != 1 for ids in answers)
                or len({ids[0] for ids in answers}) != len(labels)
            ):
                raise KnackError("Check the SmolVLM tokenizer and image token configuration.")
            self._answers = [ids[0] for ids in answers]

            # No Hub lookup, checkpoint code, pickle fallback or adapter-selected base.
            weights = load_file(base / "model.safetensors", device="cpu")
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(0)
                config.dtype = config.text_config.dtype = vision.dtype = torch.float32
                backbone = Idefics3ForConditionalGeneration(config)
                backbone.load_state_dict(weights, strict=True)
                self._model = (
                    backbone.requires_grad_(False)
                    if frozen
                    else get_peft_model(backbone, LoraConfig(**_LORA))
                )
            self._model.eval()
        if adapter is not None:
            self._restore(adapter)

    def _state(self) -> dict[str, Tensor]:
        from peft import get_peft_model_state_dict

        return get_peft_model_state_dict(self._model, save_embedding_layers=False)

    def _restore(self, adapter: dict[str, bytes]) -> None:
        error = "Use an intact vision adapter from the same recipe and base."
        with _guard(error):
            import torch
            from safetensors.torch import load

            if (
                set(adapter) != {_CONFIG_NAME, _WEIGHTS_NAME}
                or adapter[_CONFIG_NAME] != _CONFIG
                or len(adapter[_WEIGHTS_NAME]) > 4 * 1024 * 1024
            ):
                raise KnackError(error)
            saved = load(adapter[_WEIGHTS_NAME])
            expected = self._state()
            if saved.keys() != expected.keys():
                raise KnackError(error)
            # Copy into the fixed PEFT adapter only. Never interpret supplied module names.
            for name, target in expected.items():
                value = saved[name]
                if (
                    value.shape != target.shape
                    or value.dtype != target.dtype
                    or not torch.isfinite(value).all()
                ):
                    raise KnackError(error)
                target.copy_(value)

    def export(self) -> dict[str, bytes]:
        with _guard("Could not save the vision adapter."):
            from safetensors.torch import save

            tensors = {k: v.detach().cpu().contiguous() for k, v in self._state().items()}
            return {_CONFIG_NAME: _CONFIG, _WEIGHTS_NAME: save(tensors)}

    def _logits(self, image: bytes | str) -> Tensor:
        if self._text_only:
            if not isinstance(image, str):
                raise KnackError("Use text for the text-only recipe.")
            # Never treat a message as an image path or an Idefics control token.
            prompt = self._prompt.replace("<image>", image.replace("<", "‹") + "\n", 1)
            inputs = self._processor.tokenizer(
                prompt, return_tensors="pt", return_token_type_ids=False
            )
            if inputs["input_ids"].shape[-1] > 512:
                raise KnackError("Shorten messages or the question to fit 512 tokens.")
        else:
            inputs = self._processor(images=_decode(image), text=self._prompt, return_tensors="pt")
        inputs = {name: t.to(self._device) for name, t in inputs.items()}
        # Only the next answer token is supervised. No prompt/image token is a target.
        output = self._model(**inputs, use_cache=False, logits_to_keep=1)
        return output.logits[0, -1, self._answers]

    def fit(
        self,
        examples: list[tuple[bytes | str, str]],
        epochs: int = 1,
        *,
        learning_rate: float = _LR,
        device: str = "cpu",
    ) -> dict:
        if self._frozen:
            raise KnackError("The frozen base cannot be trained.")
        with _guard("Could not train the vision adapter. Check the examples and local base."):
            import torch

            if type(epochs) is not int or not 1 <= epochs <= 10 or not examples:
                raise KnackError("Supply training examples and choose one to ten epochs.")
            if any(label not in self._labels for _, label in examples):
                raise KnackError("Use a listed category for every training example.")
            self._model.to(device)
            self._device = device
            trainable = [p for p in self._model.parameters() if p.requires_grad]
            initial = [p.detach().clone() for p in trainable]
            optimizer = torch.optim.AdamW(trainable, lr=learning_rate, foreach=False)
            rng = random.Random(0)
            order = list(range(len(examples)))
            total_loss = 0.0
            self._model.train()
            try:
                for _ in range(epochs):
                    rng.shuffle(order)
                    for i in order:
                        image, label = examples[i]
                        optimizer.zero_grad(set_to_none=True)
                        logits = self._logits(image)
                        target = torch.tensor(self._labels.index(label), device=device)
                        loss = torch.nn.functional.cross_entropy(logits, target)
                        if not torch.isfinite(loss):
                            raise KnackError(
                                "Vision training produced invalid loss. Check the base."
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                        optimizer.step()
                        total_loss += loss.item()
            finally:
                self._model.eval()
            if not any(not torch.equal(p, q) for p, q in zip(trainable, initial, strict=True)):
                raise KnackError("No vision adapter weights changed. Check the new examples.")
            steps = len(examples) * epochs
            return {
                "examples": len(examples),
                "epochs": epochs,
                "steps": steps,
                "mean_loss": total_loss / steps,
                "trainable_parameters": sum(p.numel() for p in trainable),
                "total_parameters": sum(p.numel() for p in self._model.parameters()),
                "rank": _LORA["r"],
                "learning_rate": learning_rate,
                "device": device,
            }

    def predict(self, image: bytes | str) -> dict:
        with _guard("Could not classify this input. Check the local base and adapter."):
            import torch

            with torch.inference_mode():
                probabilities = self._logits(image).softmax(dim=0)
                if not torch.isfinite(probabilities).all():
                    raise KnackError("Vision scores are invalid. Check the base and adapter.")
                score, index = probabilities.max(dim=0)
                return {"label": self._labels[index.item()], "score": score.item()}
