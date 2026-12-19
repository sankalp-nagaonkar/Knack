"""Client-independent actions. Only summaries and relative paths leave the workspace."""

import hashlib
import json
import math
from collections import Counter
from importlib.resources import files
from typing import Literal

from . import learning, predict
from .errors import KnackError
from .files import Workspace, csv_bytes
from .sources import (
    HISTORY,
    INBOX,
    RESULTS,
    catalog,
    check_version,
    encode,
    read_record,
    resolve,
    slug,
    stamp,
)

Backend = Literal["auto", "builtin", "tuiml"]
REGISTRY = ".knack/models"
DEMO_NAME = "card-mail"
DEMO_TASK = "Sort card messages into Delivery, PIN or Refund. Flag uncertain messages."


def preview(
    ws: Workspace,
    source: str | None = None,
    text_column: str | None = None,
    label_column: str | None = None,
) -> dict:
    if not source:
        return catalog(ws)
    return resolve(ws, source, text_column, label_column).preview()


def _folder(key: str, version: str) -> str:
    return f"{RESULTS}/models/{slug(key)}/{check_version(version)}"


def _lookup(ws: Workspace, key: str, version: str | None) -> tuple[str, dict]:
    path = f"{REGISTRY}/{slug(key)}"
    if version is None:
        versions = ws.children(path)
        if not versions:
            raise KnackError("No saved model with that name. List your models or train one first.")
        version = max(versions)
    receipt = read_record(ws, f"{path}/{check_version(version)}/receipt.json")
    return version, receipt


def list_models(ws: Workspace, name: str | None = None) -> dict:
    """List latest versions by default or the history for one name."""
    keys = [slug(name)] if name else ws.children(REGISTRY)
    models = []
    for key in keys:
        versions = sorted(ws.children(f"{REGISTRY}/{slug(key)}"), reverse=True)
        for version in versions if name else versions[:1]:
            _, receipt = _lookup(ws, key, version)
            models.append(
                {
                    "name": key,
                    "version": version,
                    "folder": _folder(key, version),
                    "macro_f1": receipt["macro_f1"],
                    "bytes": receipt["bytes"],
                }
            )
            if len(models) >= 100:
                return {"models": models, "limit": 100}
    return {"models": models}


def _evidence(report: dict) -> dict:
    """Omit validation matrices and any high-cardinality detail from the chat."""
    test = report["test"]
    result = {
        "selected": report["selected"],
        "split": report["split"],
        "duplicates": report["duplicates"],
        "candidates": len(report["candidates"]),
    }
    if test is not None:
        result["test"] = {
            key: test[key]
            for key in ("accuracy", "macro_f1", "review_rate", "auto_errors", "auto_sorted")
        }
        if len(test["per_label"]) <= 10:
            result["test"]["per_label"] = test["per_label"]
    return result


def fit_and_evaluate(
    ws: Workspace,
    name: str,
    task: str,
    source: str,
    min_f1: float = 0.8,
    text_column: str | None = None,
    label_column: str | None = None,
    backend: Backend = "auto",
) -> dict:
    """Only publish complete, passing models; record the source of their labels."""
    key = slug(name)
    if not task.strip() or len(task) > 500:
        raise KnackError("Describe the sorting task in one or two sentences.")
    if not math.isfinite(min_f1) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum macro F1 between zero and one.")
    if source == INBOX:
        raise KnackError("The sample inbox is for prediction only. Use demo:history to train.")
    data = resolve(ws, source, text_column, label_column)
    info = data.preview()
    if not info["ready_to_try"]:
        return {"status": "more_labels_needed", **info}
    labeled = [(text, label) for text, label in data.rows if label is not None]
    model, report = learning.fit(labeled, min_f1=min_f1, backend=backend)
    result = {
        "name": key,
        "excluded_unlabeled": info["unlabeled"],
        "min_f1": min_f1,
        **_evidence(report),
    }
    version = stamp()
    card = {
        "name": key,
        "version": version,
        "task": task.strip(),
        "source": source,
        "text_column": text_column,
        "label_column": label_column,
        "fingerprint": data.fingerprint,
        "provenance": data.provenance,
        "human_reviewed": data.confirmed,
        "excluded_unlabeled": info["unlabeled"],
        "min_f1": min_f1,
        "evaluation": report,
    }
    if source == HISTORY:
        card["data_credit"] = json.loads(
            files("knack").joinpath("samples", "source.json").read_text(encoding="utf-8")
        )
    if model is None:
        path = f"{RESULTS}/evaluation-{key}-{version}.json"
        ws.save(path, encode(card))
        return {
            "status": "target_missed",
            **result,
            "report": path,
            "next": "No new model saved. Check category overlap and collect fresh labels before retrying.",
        }
    folder = _folder(key, version)
    payload = json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    card.update({"model_sha256": digest, "model_bytes": len(payload)})
    ws.save(f"{folder}/model.json", payload)
    ws.save(f"{folder}/predict.py", files("knack").joinpath("predict.py").read_bytes())
    ws.save(f"{folder}/report.json", encode(card))
    ws.save(
        f"{folder}/README.txt",
        (
            b"This is your Knack text sorter.\n\n"
            b"Keep this whole folder private. A learned vocabulary can reveal sensitive words.\n"
            b"report.json records the source of the labels, test scores and mistakes.\n"
            b"Only use copies you trust. With Python 3.12, in this folder run:\n\n"
            b'  python3 -I -S predict.py model.json "A new message goes here"\n\n'
            b"No Knack, assistant, network or third-party packages are needed.\n"
            b"A score is not a guarantee. Check anything marked for review.\n"
        ),
    )
    # This is the commit point. Never select partially written models as latest.
    ws.save(
        f"{REGISTRY}/{key}/{version}/receipt.json",
        encode(
            {
                "sha256": digest,
                "bytes": len(payload),
                "macro_f1": report["test"]["macro_f1"],
            }
        ),
    )
    return {
        "status": "saved",
        **result,
        "version": version,
        "folder": folder,
        "model_bytes": len(payload),
        "report": f"{folder}/report.json",
        "next": "Use run_saved with this name on a different file. Check reviewed rows yourself.",
    }


def load_model(ws: Workspace, name: str, version: str | None = None) -> tuple[str, dict]:
    key = slug(name)
    version, receipt = _lookup(ws, key, version)
    payload = ws.load(f"{_folder(key, version)}/model.json")
    if hashlib.sha256(payload).hexdigest() != receipt["sha256"]:
        raise KnackError(
            "This model has changed. Restore a trusted copy or use an earlier version."
        )
    return version, json.loads(payload)


def run_saved(
    ws: Workspace,
    name: str,
    source: str,
    version: str | None = None,
    text_column: str | None = None,
) -> dict:
    key = slug(name)
    version, model = load_model(ws, key, version)
    data = resolve(ws, source, text_column)
    output = []
    reviewed = 0
    counts = Counter()
    for number, (text, _) in enumerate(data.rows, 1):
        prediction = predict.predict(model, text)
        label = prediction["label"]
        if prediction["review"]:
            reviewed += 1
        else:
            counts[label] += 1
        output.append(
            [
                str(number),
                text,
                "review" if prediction["review"] else "sorted",
                label,
                f"{prediction['score']:.5f}",
            ]
        )
    path = f"{RESULTS}/{key}-{stamp()}.csv"
    ws.save(path, csv_bytes(["row", "message", "action", "suggested_category", "score"], output))
    return {
        "name": key,
        "version": version,
        "rows": len(output),
        "sorted": dict(sorted(counts.items())),
        "needs_review": reviewed,
        "file": path,
    }


def demo(ws: Workspace, backend: Backend = "auto") -> dict:
    trained = fit_and_evaluate(ws, DEMO_NAME, DEMO_TASK, HISTORY, backend=backend)
    if trained["status"] != "saved":
        return {"training": trained}
    return {
        "training": trained,
        "batch": run_saved(ws, DEMO_NAME, INBOX, trained["version"]),
        "note": "Three categories from BANKING77 only. The illustrative inbox is not a quality test.",
    }
