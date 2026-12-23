"""Optional Laya 0.6 runtime. Keep the base immutable; serialize only LoRA factors."""

import math
from itertools import batched
from pathlib import Path

import torch
from laya.common import QTYPES, collate_items, temp_bucket
from safetensors.torch import load, save
from torch import nn
from torch.nn import functional as F

from ._laya import load_agent
from .errors import KnackError
from .recipes import Artifacts, training_device

_FILE = "adapter.safetensors"
_RANK = 8
_SCALE = 16 / _RANK
_TARGETS = ("attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo")
_BATCH = 16


def _budget(device: str, length: int) -> tuple[int, bool]:
    # Conservative microbatches; accumulate to the same effective batch size.
    if device == "cuda":
        available = torch.cuda.mem_get_info()[0]
    elif device == "mps":
        available = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    else:
        available = 0
    limit = 8 if available >= 8 * 2**30 else 4 if available >= 2 * 2**30 else 1
    return min(limit, max(1, 512 // length)), device == "cuda" and torch.cuda.is_bf16_supported()


class _Projection(nn.Module):
    def __init__(self, base: nn.Linear, generator: torch.Generator):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(_RANK, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, _RANK))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5), generator=generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * _SCALE


def _attach(model: nn.Module, weights: Artifacts | None) -> dict[str, nn.Parameter]:
    """Attach only reviewed ModernBERT projections. Never pass arbitrary keys to load_state_dict."""
    if getattr(model.encoder.config, "model_type", None) != "modernbert":
        raise KnackError("LoRA requires a ModernBERT Laya checkpoint. Check KNACK_LAYA_DIR.")
    layers = model.encoder.layers
    generator = torch.Generator().manual_seed(24)
    for layer in layers[-4:]:
        for path in _TARGETS:
            projection = layer.get_submodule(path)
            if not isinstance(projection, nn.Linear) or projection.weight.requires_grad:
                raise KnackError("Expected frozen ModernBERT projections.")
            layer.set_submodule(path, _Projection(projection, generator))
    params = {key: p for key, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * min(len(layers), 4) * len(_TARGETS) or not params:
        raise KnackError("Unexpected trainable parameters. Check the Laya base.")
    if weights is not None:
        tensors = load(weights[_FILE])
        if tensors.keys() != params.keys():
            raise KnackError("Incomplete LoRA adapter. Restore the original model files.")
        with torch.no_grad():
            for key, p in params.items():
                t = tensors[key]
                if t.shape != p.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                    raise KnackError("Invalid LoRA tensor. Restore the original model files.")
                p.copy_(t)
    return params


class LayaLoRA:
    def __init__(self, config: dict, base: Path):
        self.base = base
        self.labels = config["labels"]
        self.rate = config.get("learning_rate", 0.0004)
        self.question = {"type": "choice", "criteria": self.labels, "instructions": config["task"]}

    def predict(self, weights: Artifacts | None, items: list[str]) -> list[dict]:
        agent = load_agent(self.base)
        agent.model.requires_grad_(False)
        if weights:
            _attach(agent.model, weights)
            agent.model.eval()
        if not items:
            return []
        replies = agent.predict_batch(items, {"category": self.question}, batch_size=4)
        results = []
        for reply in replies:
            if reply["usage"].get("options"):
                raise KnackError(
                    "Laya could not distinguish all choices. Use short distinct names."
                )
            probs = reply["answers"]["category"]["probabilities"]
            if (
                set(probs) != set(self.labels)
                or not math.isclose(sum(probs.values()), 1, abs_tol=0.001)
                or not all(0 <= p <= 1 for p in probs.values())
            ):
                raise KnackError("Invalid Laya probabilities. Check your checkpoint.")
            first, second, *_ = sorted(self.labels, key=probs.get, reverse=True)
            score = probs[first]
            review = (
                first.casefold() == "other"
                or reply["usage"]["truncated"]
                or score < 0.70
                or score - probs[second] < 0.20
            )
            results.append({"label": first, "score": score, "review": review})
        return results

    def fit(
        self, examples: list[tuple[str, str]], epochs: int, parent: Artifacts | None
    ) -> tuple[Artifacts, dict]:
        agent = load_agent(self.base)
        model = agent.model.eval().requires_grad_(False)
        params = _attach(model, parent or None)
        # Use the pinned agent's tokenizer, marker order, layout and temperature, not
        # a second approximation to its prompt. Only training rows enter this method.
        q = {"category": agent._to_internal(self.question)}
        entries = []
        for text, label in examples:
            (item,) = agent._encode_state(text, ["category"], q)
            if item["options"]["options_distinct"] != len(self.labels):
                raise KnackError("Choose shorter, distinct category names.")
            if item["state_stats"]["truncated"]:
                raise KnackError("Shorten long training messages. Laya truncated an example.")
            entries.append([{**item, "label": self.labels.index(label)}])
        choice = QTYPES["choice"]
        scale = agent.temperature_by_options.get(
            temp_bucket(choice, len(self.labels)), agent.temperature[choice]
        )
        device = training_device()
        model.to(device)
        micro, bf16 = _budget(device, max(len(group[0]["ids"]) for group in entries))
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.rate, foreach=False)
        generator = torch.Generator().manual_seed(24)
        for _ in range(epochs):
            order = torch.randperm(len(entries), generator=generator).tolist()
            for batch in batched(order, _BATCH):
                optimizer.zero_grad(set_to_none=True)
                for indexes in batched(batch, micro):
                    tensors = collate_items([entries[i] for i in indexes], agent.tok.pad_token_id)
                    target = tensors.pop("label").to(device)
                    tensors.pop("meta")
                    inputs = {name: t.to(device) for name, t in tensors.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                        logits, _ = model(**inputs)
                    loss = F.cross_entropy(logits / scale, target, reduction="sum")
                    (loss / len(batch)).backward()
                nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
        factors = {
            k: p.detach().cpu().contiguous() for k, p in model.named_parameters() if k in params
        }
        if not all(torch.isfinite(t).all() for t in factors.values()) or not any(
            t.any() for k, t in factors.items() if k.endswith(".b")
        ):
            raise KnackError("No usable LoRA update. Check the training data and checkpoint.")
        return {_FILE: save(factors)}, {
            "device": device,
            "precision": "bf16" if bf16 else "fp32",
            "microbatch": micro,
            "batch": _BATCH,
            "learning_rate": self.rate,
            "epochs": epochs,
            "rank": _RANK,
            "trainable": sum(t.numel() for t in factors.values()),
        }
