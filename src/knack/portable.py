"""Build a stand-alone, network-free HTML copy of a trained text sorter."""

import base64
import hashlib
import json
from importlib.resources import files
from string import Template

from .sources import INBOX, sample


def _resource(name: str) -> str:
    return files("knack").joinpath("web", name).read_text(encoding="utf-8")


def _csp_hash(text: str) -> str:
    return "sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def portable_page(name: str, model: dict, evaluation: dict, *, demo: bool = False) -> bytes:
    """Embed weights and aggregate counts, never source rows, paths or user instructions."""
    test = evaluation["test"]
    payload = {
        "name": name,
        "model": model,
        "split": evaluation["split"],
        "test": {
            "correct": sum(row["correct"] for row in test["per_label"].values()),
            "sorted": test["auto_sorted"],
            "errors": test["auto_errors"],
            "labels": [
                {"name": label, "correct": row["correct"], "total": row["support"]}
                for label, row in test["per_label"].items()
            ],
            "mistakes": sorted(test["mistakes"], key=lambda row: -row["count"])[:5],
        },
        "examples": [text for text, _ in sample(INBOX)] if demo else [],
    }
    # Never interpolate user data into executable code, markup or attributes.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    script = '"use strict";\n' + _resource("predict.js") + "\n" + _resource("sort.js")
    style = _resource("sort.css")
    return (
        Template(_resource("sort.html"))
        .substitute(
            data=data,
            script=script,
            style=style,
            script_hash=_csp_hash(script),
            style_hash=_csp_hash(style),
        )
        .encode()
    )
