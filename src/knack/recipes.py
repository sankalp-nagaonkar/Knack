"""Reviewed training recipes. Never resolve code or a checkpoint path from user input.

A model (pinned data), recipe (how to adapt it) and version (the result of one
run) have different identities. Only the small bindings below know library APIs.
"""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from . import laya_engine
from .errors import KnackError

type Artifacts = dict[str, bytes]
type Item = str | bytes


class Runtime(Protocol):
    """Receive only the train split. Evaluation always reads serialized bytes."""

    def __init__(self, config: dict, base: Path | None): ...
    def fit(
        self, examples: list[tuple[Item, str]], epochs: int, parent: Artifacts | None
    ) -> tuple[Artifacts, dict]: ...
    def predict(self, weights: Artifacts | None, items: list[Item]) -> list[dict]: ...


@dataclass(frozen=True)
class Recipe:
    key: str
    model: str
    method: str
    runner: type[Runtime]
    files: tuple[str, ...]
    max_rows: int
    max_classes: int
    modality: str = "text"
    base: str | None = None
    max_epochs: int = 1
    update_epochs: int | None = None
    max_update_epochs: int = 10
    compare_base: bool = False
    revision: int = 1

    def check_config(self, config: dict) -> None:
        # Version 0.2 omitted both keys, but its original recipe IDs are unambiguous.
        legacy = self.key in ("system1", "vision") and not {
            "recipe_revision",
            "recipe",
        }.intersection(config)
        if not legacy and (
            config.get("recipe") != self.key or config.get("recipe_revision") != self.revision
        ):
            raise KnackError(
                "This recipe version is not supported. Use the original Knack runtime."
            )

    def describe(self) -> dict:
        return {
            "backend": self.key,
            "revision": self.revision,
            "model": self.model,
            "method": self.method,
            "input": self.modality,
            "base": self.base,
            "max_rows": self.max_rows,
            "max_classes": self.max_classes,
            "max_epochs": self.max_epochs,
            "update_epochs": self.update_epochs,
            "max_update_epochs": self.max_update_epochs if self.update_epochs else None,
            "compare_base": self.compare_base,
        }


class _Laya:
    def __init__(self, config, base):
        self.labels = config["labels"]

    def fit(self, examples, epochs, parent):
        if parent is None:
            return laya_engine.train(examples, self.labels)
        return laya_engine.fine_tune(parent, self.labels, examples, epochs=epochs)

    def predict(self, weights, items):
        return laya_engine.predict_batch(weights, self.labels, items)


class _Vision:
    def __init__(self, config, base):
        self.args = (base, config["task"], config["labels"])

    def fit(self, examples, epochs, parent):
        from .vision_engine import VisionModel

        model = VisionModel(*self.args, parent)
        stats = model.fit(examples, epochs)
        return model.export(), stats

    def predict(self, weights, items):
        from .vision_engine import VisionModel

        model = VisionModel(*self.args, weights, frozen=weights is None)
        answers = []
        for item in items:
            decision = model.predict(item)
            answers.append({**decision, "review": decision["score"] < 0.70})
        return answers


# No entry points, eval, user-supplied imports or automatic downloads.
COMPACT = ("auto", "builtin", "tuiml")
ENGINES = MappingProxyType(
    {
        spec.key: spec
        for spec in (
            Recipe(
                "system1",
                "laya-bert",
                "scratch",
                _Laya,
                laya_engine._FILES,
                2000,
                6,
                update_epochs=4,
            ),
            Recipe(
                "vision",
                "smolvlm-256m",
                "lora",
                _Vision,
                ("adapter_config.json", "adapter_model.safetensors"),
                100,
                8,
                modality="image",
                base="smolvlm",
                max_epochs=10,
                update_epochs=1,
                compare_base=True,
            ),
        )
    }
)
BACKENDS = (*COMPACT, *ENGINES)


def recipe(key: str) -> Recipe:
    if key not in ENGINES:
        raise KnackError("Unsupported recipe. Use a trusted Knack export.")
    return ENGINES[key]


def modality(key: str) -> str:
    return "text" if key in (*COMPACT, "text") else recipe(key).modality


def validate_training(key: str, epochs: int) -> None:
    if key not in BACKENDS:
        raise KnackError("Choose a supported local training backend.")
    limit = 1 if key in COMPACT else recipe(key).max_epochs
    if type(epochs) is not int or not 1 <= epochs <= limit:
        raise KnackError(f"Choose 1 to {limit} epochs for this recipe.")
