"""Client-independent actions. Only summaries and relative paths leave the workspace."""

import hashlib
import json
import math
from collections import Counter
from importlib.resources import files
from time import perf_counter
from typing import Literal

from . import advanced, assessment, hf_models, learning, predict, recipes
from .errors import KnackError
from .files import Workspace, csv_bytes
from .portable import portable_page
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

Backend = Literal[*recipes.BACKENDS]
REGISTRY = ".knack/models"
DEMO_NAME = "card-mail"
DEMO_TASK = "Sort card messages into Delivery, PIN or Refund. Flag uncertain messages."


def preview(
    ws: Workspace,
    source: str | None = None,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    if not source:
        return catalog(ws)
    return resolve(ws, source, text_column, label_column, review_scope=review_scope).preview()


def _folder(key: str, version: str) -> str:
    return f"{RESULTS}/models/{slug(key)}/{check_version(version)}"


def _lookup(ws: Workspace, key: str, version: str | None) -> tuple[str, dict]:
    path = f"{REGISTRY}/{slug(key)}"
    if version is None:
        versions = ws.children(path)
        if not versions:
            raise KnackError("No saved model with that name. List your models or train one first.")
        version = _active(ws, key, versions)
        if version is not None and version not in versions:
            raise KnackError("The selected version is missing. Restore it or choose another.")
        if version is None:
            raise KnackError(
                "No active version. Choose a saved candidate explicitly or select a default."
            )
    receipt = read_record(ws, f"{path}/{check_version(version)}/receipt.json")
    return version, receipt


def _active(ws: Workspace, key: str, versions: list[str]) -> str | None:
    # Never activate candidates implicitly, even if all previous defaults are gone.
    folder = f".knack/selections/{slug(key)}"
    event = max(ws.children(folder), default="")
    for version in sorted(versions, reverse=True):
        if version < event:
            break
        _, receipt = _lookup(ws, key, version)
        if not receipt.get("parent_version") and not receipt.get("staged"):
            return version
    if event:
        selected = read_record(ws, f"{folder}/{check_version(event)}/choice.json").get("version")
        # Return the explicit pin even when missing. Listing can offer rollback
        # choices, but unpinned inference must never fall back to a different one.
        return check_version(selected)
    return None


def use_version(ws: Workspace, name: str, version: str) -> dict:
    """Append a reversible default selection; never alter a model or its history."""
    key = slug(name)
    version, receipt, config, artifacts = _restore(ws, key, check_version(version))
    if "recipe" in receipt or "files" in receipt or "index_sha256" in receipt:
        assessment._read_index(_index(ws, key, version, receipt))
    if receipt.get("recipe", "text") != "text":
        # An empty batch loads the saved checkpoint in the actual optional
        # runtime, without reading any workspace inputs or making predictions.
        advanced.decide(receipt["recipe"], artifacts, config, advanced.Batch([]), [])
    event = stamp()
    ws.publish_record(f".knack/selections/{key}/{event}/choice.json", encode({"version": version}))
    return {"name": key, "version": version, "selection": event, "status": "selected"}


def list_models(ws: Workspace, name: str | None = None) -> dict:
    """Show the default (or newest inactive candidate if none); a name shows history."""
    keys = [slug(name)] if name else ws.children(REGISTRY)
    models = []
    for key in keys:
        versions = sorted(ws.children(f"{REGISTRY}/{slug(key)}"), reverse=True)
        if not versions:
            continue
        active = _active(ws, key, versions)
        missing = active is not None and active not in versions
        if missing:
            active = None
        for version in versions if name else [active or versions[0]]:
            _, receipt = _lookup(ws, key, version)
            models.append(
                {
                    "name": key,
                    "version": version,
                    "folder": _folder(key, version),
                    "active": version == active,
                    **(
                        {"warning": "Selected version missing. Choose a new default."}
                        if missing
                        else {}
                    ),
                    "parent_version": receipt.get("parent_version"),
                    "recipe": receipt.get("recipe", "text"),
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
    if "search" in report:
        result["search"] = report["search"]
    if "comparison" in report:
        result.update(reference=report["reference"], comparison=report["comparison"])
    if test is not None:
        result["test"] = {
            key: test[key]
            for key in ("accuracy", "macro_f1", "review_rate", "auto_errors", "auto_sorted")
        }
        if len(test["per_label"]) <= 10:
            result["test"]["per_label"] = test["per_label"]
    return result


def _failure(report: dict) -> str:
    tested = report["test"]
    stage = "holdout" if tested is not None else "validation"
    results = [tested] if tested is not None else [c["validation"] for c in report["candidates"]]
    if all(row["review_rate"] == 1 for row in results):
        return f"Every {stage} example needed human review. No decisions could be automated."
    if any(row["macro_f1"] >= report["min_f1"] for row in results):
        return f"The only models that met the {stage} score flagged every example for review."
    return f"No model reached the required macro F1 on {stage} examples."


def _data(ws, recipe, source, text_column, label_column=None, review_scope=None):
    if recipes.modality(recipe) == "image" and (
        source in (HISTORY, INBOX) or source.startswith(("lesson:", "dataset:")) or review_scope
    ):
        raise KnackError("Use an approved local file of image paths, not a lesson or text review.")
    return resolve(ws, source, text_column, label_column, review_scope=review_scope)


def fit_and_evaluate(
    ws: Workspace,
    name: str,
    task: str,
    source: str,
    min_f1: float = 0.8,
    text_column: str | None = None,
    label_column: str | None = None,
    backend: Backend = recipes.DEFAULT,
    epochs: int = 1,
    review_scope: str | None = None,
    *,
    stage_only: bool = False,
) -> dict:
    """Only publish complete, passing models; record the source of their labels."""
    key = slug(name)
    if not task.strip() or len(task) > 500:
        raise KnackError("Describe the sorting task in one or two sentences.")
    if not math.isfinite(min_f1) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum macro F1 between zero and one.")
    if source == INBOX:
        raise KnackError("The sample inbox is for prediction only. Use demo:history to train.")
    recipes.validate_training(backend, epochs)
    data = _data(ws, backend, source, text_column, label_column, review_scope)
    if data.evaluation_only:
        raise KnackError("Use a training split. Keep this dataset for assessment or benchmarking.")
    # For images, path spelling does not tell us whether two inputs are different.
    batch = advanced.inputs(ws, backend, data.rows, labeled_only=True)
    data.rows = batch.rows
    info = data.preview()
    if not info["ready_to_try"]:
        return {"status": "more_labels_needed", **info}
    labeled = [(text, label) for text, label in data.rows if label is not None]
    config = None
    if backend == recipes.DEFAULT:
        backend = hf_models.select_text(len(info["labels"]), len(batch.rows))
        recipes.validate_training(backend, epochs)
    if backend in recipes.ENGINES:
        stage_only = stage_only or recipes.recipe(backend).compare_base
        artifacts, config, report = advanced.train(backend, batch, task.strip(), min_f1, epochs)
        recipe = backend
    else:
        recipe = "text"
        model, report = learning.fit(labeled, min_f1=min_f1, backend=backend)
        artifacts = None
        if model is not None:
            payload = json.dumps(
                model, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
            artifacts = {"model.json": payload}
    result = {
        "name": key,
        "recipe": recipe,
        "excluded_unlabeled": info["unlabeled"],
        "min_f1": min_f1,
        **_evidence(report),
    }
    version = stamp()
    card = {
        "name": key,
        "version": version,
        "operation": "train",
        "staged": stage_only,
        "backend": backend,
        "epochs": epochs,
        "task": task.strip(),
        "recipe": recipe,
        "source": source,
        "text_column": text_column,
        "label_column": label_column,
        "review_scope": review_scope,
        "fingerprint": data.fingerprint,
        "effective_rows_sha256": _sha(encode(data.rows)),
        "decision_versions": data.decision_versions,
        "provenance": data.provenance,
        "human_reviewed": data.confirmed,
        "excluded_unlabeled": info["unlabeled"],
        "min_f1": min_f1,
        "evaluation": report,
    }
    if data.public_dataset:
        card["public_dataset"] = data.public_dataset
    if source == HISTORY:
        if report["test"]:
            result["test"]["mistakes"] = report["test"]["mistakes"]
        card["data_credit"] = json.loads(
            files("knack").joinpath("samples", "source.json").read_text(encoding="utf-8")
        )
    return _publish(ws, card, result, artifacts, config, assessment.index_bytes(labeled))


def _publish(ws, card, result, artifacts, config, index):
    key, version, recipe = card["name"], card["version"], card["recipe"]
    report = card["evaluation"]
    if recipe in recipes.ENGINES:
        card["training_recipe"] = recipes.recipe(recipe).describe()
        card["split_sha256"] = report["split_sha256"]
        if config.get("base_sha256"):
            card["base_sha256"] = config["base_sha256"]
    if artifacts is None:
        path = f"{RESULTS}/evaluation-{key}-{version}.json"
        result["reason"] = card["reason"] = report.get("reason") or _failure(report)
        ws.save(path, encode(card))
        return {
            "status": "target_missed",
            **result,
            "report": path,
            "next": "No new model saved. Check category overlap and collect fresh labels before retrying.",
        }
    folder = _folder(key, version)
    weights_bytes = sum(map(len, artifacts.values()))
    if recipe == "text":
        payload = artifacts["model.json"]
        model = json.loads(payload)
        card.update({"model_sha256": _sha(payload), "model_bytes": len(payload)})
        ws.save(f"{folder}/predict.py", files("knack").joinpath("predict.py").read_bytes())
        ws.save(
            f"{folder}/Sort.html", portable_page(key, model, report, demo=card["source"] == HISTORY)
        )
        result["browser"] = f"{folder}/Sort.html"
        instructions = (
            "Open Sort.html in a recent browser. It works without a connection.\n"
            "Or, with Python 3.12, in this folder run:\n"
            '  python3 -I -S predict.py model.json "A new message goes here"\n'
            "Neither method needs Knack, an assistant or third-party packages."
        )
    else:
        artifacts["recipe.json"] = encode(config)
        instructions = (
            f"Use the Knack {recipe} runtime in the original workspace.\n"
            f"  knack --workspace FOLDER run {key} NEW_FILE --version {version}\n"
            "Keep recipe.json and any accompanying safetensors files together."
        )
        spec = recipes.recipe(recipe)
        if spec.base:
            instructions += (
                f"\nThis recipe requires its original base. Set {hf_models.ENV[spec.base]}"
                " to the same trusted checkpoint."
            )
        if spec.modality == "image":
            instructions += " Use a list of image paths for NEW_FILE."
    hashes = {name: _sha(content) for name, content in artifacts.items()}
    card["files_sha256"] = hashes
    for filename, content in artifacts.items():
        ws.save(f"{folder}/{filename}", content)
    ws.save(f"{folder}/report.json", encode(card))
    ws.save(
        f"{folder}/README.txt",
        (
            "This is your Knack sorter. Keep the whole folder private.\n"
            "Models can reveal sensitive information. Only open files you trust.\n"
            "report.json records the source of the labels, test scores and mistakes.\n\n"
            f"{instructions}\n\nA score is not a guarantee. Check any row marked for review.\n"
        ).encode(),
    )
    ws.save(_index_path(key, version), index)
    # Nothing in the version registry until weights, report and private index exist.
    staged = bool(card.get("parent_version") or card.get("staged"))
    receipt = {
        "staged": staged,
        "recipe": recipe,
        "files": hashes,
        "index_sha256": _sha(index),
        "bytes": weights_bytes,
        "macro_f1": report["test"]["macro_f1"],
        "min_f1": card["min_f1"],
        "parent_version": card.get("parent_version"),
    }
    if recipe == "text":
        receipt["sha256"] = hashes["model.json"]
    ws.publish_record(f"{REGISTRY}/{key}/{version}/receipt.json", encode(receipt))
    return {
        "status": "saved",
        "activation": "candidate" if staged else "active",
        **result,
        "version": version,
        "folder": folder,
        "model_bytes": weights_bytes,
        "report": f"{folder}/report.json",
        "next": (
            "No default changed. Check this candidate on fresh data before selecting a version."
            if staged
            else "Use this saved model on a different file. Check flagged rows yourself."
        ),
    }


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _index_path(key: str, version: str) -> str:
    return f".knack/indexes/{key}/{version}.bin"


def _index(ws, key, version, receipt):
    if "index_sha256" not in receipt:
        raise KnackError("This older version lacks an assessment index. Train a new version first.")
    try:
        index = ws.load(_index_path(key, version))
    except KnackError:
        raise KnackError("Restore this version's missing or unreadable assessment index.") from None
    if _sha(index) != receipt["index_sha256"]:
        raise KnackError("The assessment index changed. Restore this version's original index.")
    return index


def _restore(ws: Workspace, key: str, version: str | None) -> tuple[str, dict, dict, dict]:
    version, receipt = _lookup(ws, key, version)
    folder = _folder(key, version)
    recipe = receipt.get("recipe", "text")
    if recipe == "text":
        expected = {"model.json": receipt["sha256"]}  # Includes 0.1 exports.
    else:
        spec = recipes.recipe(recipe)
        expected = receipt["files"]
        if set(expected) != set(spec.files) | {"recipe.json"} and not (
            spec.learning_rates and set(expected) == {"recipe.json"}
        ):
            raise KnackError("Incomplete model receipt. Restore a trusted version.")
    artifacts = {}
    for name, digest in expected.items():
        payload = ws.load(f"{folder}/{name}")
        if _sha(payload) != digest:
            raise KnackError(
                "This model has changed. Restore a trusted copy or use an earlier version."
            )
        artifacts[name] = payload
    config = json.loads(artifacts.pop("model.json" if recipe == "text" else "recipe.json"))
    if recipe != "text":
        spec.check_config(config)
        frozen = not artifacts
        if spec.learning_rates and config.get("frozen") is not frozen:
            raise KnackError("Incomplete pretrained version. Restore the original model files.")
    return version, receipt, config, artifacts


def load_model(ws: Workspace, name: str, version: str | None = None) -> tuple[str, dict]:
    version, receipt, model, _ = _restore(ws, slug(name), version)
    if receipt.get("recipe", "text") != "text":
        raise KnackError("Use run with a batch file for this model.")
    return version, model


def _predict(recipe: str, artifacts: dict, config: dict, batch: advanced.Batch, texts: list[str]):
    if recipe == "text":
        return [predict.predict(config, text) for text in texts]
    return advanced.decide(recipe, artifacts, config, batch, texts)


def assess_saved(
    ws: Workspace,
    name: str,
    source: str,
    version: str | None = None,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    """Evaluate frozen weights only on labeled inputs absent during fitting."""
    key = slug(name)
    version, receipt, config, artifacts = _restore(ws, key, version)
    index = _index(ws, key, version, receipt)
    recipe = receipt["recipe"]
    data = _data(ws, recipe, source, text_column, label_column, review_scope)
    batch = advanced.inputs(ws, recipe, data.rows, labeled_only=True)
    rows, counts = assessment.fresh_rows(config["labels"], index, batch.rows)
    start = perf_counter()
    texts = [text for text, _ in rows]
    before = None
    if recipe in recipes.ENGINES and recipes.recipe(recipe).compare_base:
        decisions = advanced.decide(recipe, None, config, batch, texts)
        before = learning.metrics(config["labels"], rows, decisions, perf_counter() - start)
    start = perf_counter()
    decisions = _predict(recipe, artifacts, config, batch, texts)
    test = learning.metrics(config["labels"], rows, decisions, perf_counter() - start)
    path = f"{RESULTS}/assessment-{key}-{stamp()}.json"
    evidence = assessment.summary(counts, test)
    if before is not None:
        evidence.update(
            reference="frozen_base",
            comparison={
                "fresh": {"before": advanced.aggregate(before), "after": advanced.aggregate(test)}
            },
        )
    ws.save(
        path,
        encode(
            {
                "name": key,
                "version": version,
                "source": source,
                "review_scope": review_scope,
                "human_reviewed": data.confirmed,
                "fingerprint": data.fingerprint,
                "decision_versions": data.decision_versions,
                "scored_rows_sha256": _sha(encode(rows)),
                **({"public_dataset": data.public_dataset} if data.public_dataset else {}),
                "text_column": text_column,
                "label_column": label_column,
                "provenance": data.provenance,
                "files_sha256": receipt["files"],
                **evidence,
            }
        ),
    )
    # Mistakes include raw labels. Only report these inside the approved folder.
    test.pop("mistakes")
    return {"name": key, "version": version, "report": path, **evidence}


def run_saved(
    ws: Workspace,
    name: str,
    source: str,
    version: str | None = None,
    text_column: str | None = None,
) -> dict:
    key = slug(name)
    version, receipt, config, artifacts = _restore(ws, key, version)
    recipe = receipt.get("recipe", "text")
    data = _data(ws, recipe, source, text_column)
    batch = advanced.inputs(ws, recipe, data.rows)
    predictions = _predict(recipe, artifacts, config, batch, [text for text, _ in batch.rows])
    output = []
    reviewed = 0
    counts = Counter()
    for number, ((text, _), prediction) in enumerate(zip(data.rows, predictions, strict=True), 1):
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
    input_name = "image" if recipes.modality(recipe) == "image" else "message"
    ws.save(path, csv_bytes(["row", input_name, "action", "suggested_category", "score"], output))
    return {
        "name": key,
        "version": version,
        "rows": len(output),
        "sorted": dict(sorted(counts.items())),
        "needs_review": reviewed,
        "file": path,
    }


def demo(ws: Workspace, backend: Backend = "auto") -> dict:
    existing = ws.children(f"{REGISTRY}/{DEMO_NAME}") or ws.children(
        f".knack/selections/{DEMO_NAME}"
    )
    trained = fit_and_evaluate(
        ws, DEMO_NAME, DEMO_TASK, HISTORY, backend=backend, stage_only=bool(existing)
    )
    if trained["status"] != "saved":
        return {"training": trained}
    return {
        "training": trained,
        "batch": run_saved(ws, DEMO_NAME, INBOX, trained["version"]),
        "note": "Three categories from BANKING77 only. The illustrative inbox is not a quality test.",
    }
