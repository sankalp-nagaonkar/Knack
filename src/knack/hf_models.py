"""Public checkpoint recipes. Only an explicit CLI action can fetch weights."""

import hashlib
import importlib.util
import json
import os
import shutil
import urllib.parse
import urllib.request
from importlib.resources import files
from pathlib import Path

from . import recipes
from .errors import KnackError

ENV = {"laya": "KNACK_LAYA_DIR", "smolvlm": "KNACK_SMOLVLM_DIR"}
EXTRA = {"laya": "system1", "smolvlm": "vision"}
_MODULES = {"laya": ("laya", "torch"), "smolvlm": ("peft", "torchvision", "PIL")}


def _recipes() -> dict:
    return json.loads(files("knack").joinpath("checkpoints.json").read_bytes())


def select_text(classes: int, rows: int = 0) -> str:
    """Choose only an unambiguous, configured, applicable recipe. Never guess from file contents."""
    ready = {
        e["name"]
        for e in catalog()["engines"]
        if e["dependencies_present"] and e["directory_configured"]
    }
    choices = []
    for key in recipes.pretrained_text():
        spec = recipes.recipe(key)
        if spec.base in ready and classes <= spec.max_classes and rows <= spec.max_rows:
            choices.append(key)
    if not choices:
        raise KnackError(
            "No configured pretrained text model fits this task. Check local_recipes (knack recipes) "
            "for limits, dependencies and base setup, or explicitly choose an alternative backend. "
            "Nothing downloaded or trained."
        )
    if len(choices) > 1:
        raise KnackError(
            "Several pretrained models fit. Choose a backend: " + ", ".join(choices) + "."
        )
    return choices[0]


def catalog() -> dict:
    """No network probes, file contents or absolute paths in a client response."""
    engines = []
    for name, recipe in _recipes().items():
        engines.append(
            {
                "name": name,
                "purpose": "Score frozen text decisions or adapt with LoRA"
                if name == "laya"
                else "Classify text or tune an image sorter",
                "repo": recipe["repo"],
                "revision": recipe["revision"],
                "license": recipe["license"],
                "download_bytes": sum(info["bytes"] for info in recipe["files"].values()),
                "extra": EXTRA[name],
                "dependencies_present": all(importlib.util.find_spec(m) for m in _MODULES[name]),
                "directory_configured": bool(os.environ.get(ENV[name])),
            }
        )
    return {
        "engines": engines,
        "default_backend": recipes.DEFAULT,
        "training": [spec.describe() for spec in recipes.ENGINES.values()],
        "compact": list(recipes.COMPACT),
        "note": "These are setup checks only. No weights downloaded, opened or tested.",
    }


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parts = urllib.parse.urlsplit(newurl)
        host = parts.hostname or ""
        if (
            parts.scheme != "https"
            or parts.port not in (443, None)
            or parts.username is not None
            or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))
        ):
            raise KnackError("Unexpected checkpoint redirect. No credentials were sent.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(engine: str, destination: Path, *, approved: bool = False) -> dict:
    if approved is not True:
        raise KnackError("Review the size and license first. Downloads need --approve-download.")
    if engine not in ENV:
        raise KnackError("Choose laya or smolvlm.")
    recipe = _recipes()[engine]
    try:
        destination = destination.absolute()
        if destination.parent.resolve(strict=True) != destination.parent:
            raise ValueError
        destination.mkdir(mode=0o700)
    except (OSError, ValueError, RuntimeError):
        raise KnackError("Choose a new checkpoint folder under an existing directory.") from None
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _HubRedirect())
        for name, info in recipe["files"].items():
            path = destination / name
            path.parent.mkdir(mode=0o700, exist_ok=True)
            url = f"https://huggingface.co/{recipe['repo']}/resolve/{recipe['revision']}/{name}"
            digest = hashlib.sha256()
            remaining = info["bytes"]
            # Anonymous fixed public files only. No implicit token, remote code or Hub scripts.
            with opener.open(url, timeout=90) as stream, path.open("xb") as out:
                if not stream.geturl().startswith("https://"):
                    raise KnackError("The checkpoint download did not stay on HTTPS.")
                while chunk := stream.read(min(remaining + 1, 1024 * 1024)):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise KnackError("Download larger than expected.")
                    digest.update(chunk)
                    out.write(chunk)
            if remaining or digest.hexdigest() != info["sha256"]:
                raise KnackError("Checkpoint integrity check failed.")
    except BaseException as exc:
        shutil.rmtree(destination, ignore_errors=True)
        if isinstance(exc, (KnackError, KeyboardInterrupt, SystemExit)):
            raise
        raise KnackError(
            "Download failed. Check the connection and available disk space."
        ) from None
    return {
        "engine": engine,
        "verified": True,
        "directory_variable": ENV[engine],
        "repo": recipe["repo"],
        "revision": recipe["revision"],
    }


def checkpoint(engine: str) -> tuple[Path, str]:
    """Identify the operator-provisioned local base, including processor configuration.

    A custom or miniature local model is valid but never assumed to be the public release.
    This is a change detector, not trust in a party that controls the model directory.
    """
    env = ENV[engine]
    path = Path(os.environ.get(env, ""))
    if not path.is_absolute() or not path.is_dir():
        raise KnackError(f"Set {env} to a trusted local checkpoint. No download was started.")
    required = (
        [
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ]
        if engine == "laya"
        else ["config.json", "tokenizer.json"]
    )
    names = set(_recipes()[engine]["files"]) | set(required) | {"chat_template.jinja"}
    required.append("model.safetensors")
    digest = hashlib.sha256()
    try:
        if path.resolve(strict=True) != path:
            raise ValueError
        for name in sorted(names):
            file = path / name
            if not file.exists() and name not in required:
                continue
            if not file.is_file() or file.resolve(strict=True) != file or file.stat().st_nlink != 1:
                raise ValueError
            limit = 1024 if name == "model.safetensors" else 32
            if not 0 < file.stat().st_size <= limit * 1024 * 1024:
                raise ValueError
            if name == "rl_agent_config.json" and "knack_task" in json.loads(file.read_bytes()):
                raise KnackError(
                    "Use run_saved for a fixed-choice model, not a general decision task."
                )
            with file.open("rb") as stream:
                digest.update(
                    name.encode() + b"\0" + hashlib.file_digest(stream, "sha256").digest()
                )
    except (OSError, ValueError, RuntimeError):
        raise KnackError(
            f"Check {env}. Use a complete, unlinked local folder with safetensors and tokenizer."
        ) from None
    return path, digest.hexdigest()
