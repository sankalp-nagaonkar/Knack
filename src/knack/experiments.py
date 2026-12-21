"""Run a bounded sequence of approved offline workflows, without interpreting code."""

import hashlib
import json
import math
import re
from pathlib import Path

from . import benchmark, system_one, tuning, workflow
from .errors import KnackError
from .files import _INPUT_TYPES, Workspace, _invalid_constant, _parts, _private, _unique_object
from .sources import HISTORY, INBOX, RESULTS, check_version, encode, slug, stamp

_FORMAT = "knack-run-v1"
_COLUMNS = {"text_column", "label_column", "review_scope"}
_PRODUCERS = {"train", "fine_tune"}
_LIMITS = {"min_f1", "max_auto_errors", "max_review_rate"}
_FIELDS = {
    "train": ({"name", "task"}, _COLUMNS | {"backend", "epochs", "min_f1"}),
    "fine_tune": ({"model"}, _COLUMNS | {"check_source", "epochs", "min_f1"}),
    "assess": ({"model"}, _COLUMNS | _LIMITS),
    "evaluate_prompt": ({"model"}, {"text_column", "label_column"} | _LIMITS),
    "benchmark": ({"models"}, _COLUMNS | {"repeats"} | _LIMITS),
    "run": ({"model"}, {"text_column"}),
}
_METRICS = ("accuracy", "macro_f1", "review_rate", "auto_errors", "auto_sorted")


def _word(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", value) is not None


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _source(source: str, *, local_only: bool, columns: bool) -> None:
    if not local_only:
        if source in (HISTORY, INBOX):
            return
        if source.startswith("lesson:"):
            slug(source.removeprefix("lesson:"))
            return
    if source.startswith("dataset:") and not local_only:
        check_version(source.removeprefix("dataset:"))
        if columns:
            raise KnackError("Omit column choices for a dataset snapshot.")
        return
    parts = _parts(source)
    suffix = Path(parts[-1]).suffix.lower()
    if any(map(_private, parts)) or suffix not in _INPUT_TYPES:
        raise KnackError("Choose a visible local CSV, TSV, JSONL or TXT input.")
    if columns and suffix == ".txt":
        raise KnackError("TXT inputs do not have text or label columns.")


def _check_ref(ref: object, producers: set[str]) -> None:
    if isinstance(ref, str):
        name, separator, version = ref.partition("@")
        if not name and separator and version in producers:
            return
        if name and separator and slug(name) == name:
            check_version(version)
            return
    raise KnackError("Use name@VERSION or @id of an earlier train or fine_tune step.")


def _check_step(step: object, ids: set[str], producers: set[str]) -> None:
    if (
        not isinstance(step, dict)
        or not isinstance(step.get("op"), str)
        or step["op"] not in _FIELDS
    ):
        raise KnackError("Choose op: train, fine_tune, assess, evaluate_prompt, benchmark or run.")
    op = step["op"]
    required, optional = _FIELDS[op]
    required = required | {"op", "source"}
    if not required <= step.keys():
        raise KnackError(f"Missing required fields: {', '.join(sorted(required - step.keys()))}.")
    if step.keys() - required - optional - {"id"}:
        raise KnackError("Unknown field for this operation. Check the experiment field list.")

    for key in ("source", "name", "task", "check_source", "text_column", "label_column"):
        if key in step and not _text(step[key]):
            raise KnackError(f"Use nonblank printable text for {key}.")
    if "id" in step and (not _word(step["id"]) or step["id"] in ids):
        raise KnackError("Use a unique id of 1–48 letters, numbers, underscores or hyphens.")
    if "review_scope" in step and not _word(step["review_scope"]):
        raise KnackError("Use a short review scope with letters, numbers, underscores or hyphens.")
    if "min_f1" in step and (
        type(step["min_f1"]) not in (int, float) or not 0 <= step["min_f1"] <= 1
    ):
        raise KnackError("Use a minimum macro F1 between zero and one.")
    if "max_auto_errors" in step and (
        type(step["max_auto_errors"]) is not int or step["max_auto_errors"] < 0
    ):
        raise KnackError("Use zero or a positive whole number for maximum automatic errors.")
    if "max_review_rate" in step and (
        type(step["max_review_rate"]) not in (int, float) or not 0 <= step["max_review_rate"] <= 1
    ):
        raise KnackError("Use a maximum review rate between zero and one.")
    for key, limit in (("epochs", 10), ("repeats", 5)):
        if key in step and (type(step[key]) is not int or not 1 <= step[key] <= limit):
            raise KnackError(f"Use a whole number from 1 to {limit} for {key}.")

    columns = bool(step.keys() & {"text_column", "label_column"})
    backend = step.get("backend", "builtin")
    if op == "train":
        slug(step["name"])
        if len(step["task"]) > 500:
            raise KnackError("Describe the task in no more than 500 characters.")
        if backend not in ("auto", "builtin", "tuiml", "system1", "vision"):
            raise KnackError("Choose a supported local training backend.")
        if backend != "vision" and step.get("epochs", 1) != 1:
            raise KnackError("Only vision training accepts custom epochs.")
    source = step["source"]
    if source == INBOX and op != "run":
        raise KnackError("The sample inbox is for prediction only.")
    if backend == "vision" and "review_scope" in step:
        raise KnackError("Do not apply text review scopes to vision.")
    _source(
        source,
        local_only=(op == "benchmark" and not source.startswith("dataset:"))
        or backend == "vision"
        or "review_scope" in step,
        columns=columns,
    )
    if "check_source" in step:
        if step["check_source"] == INBOX:
            raise KnackError("Use labeled check examples, not the sample inbox.")
        _source(
            step["check_source"],
            local_only=False,
            columns=columns and not step["check_source"].startswith("dataset:"),
        )
    if op == "benchmark":
        models = step["models"]
        if not isinstance(models, list) or not 1 <= len(models) <= 5:
            raise KnackError("Choose one to five benchmark model references.")
        for ref in models:
            _check_ref(ref, producers)
    elif op != "train":
        _check_ref(step["model"], set() if op == "evaluate_prompt" else producers)

    if "id" in step:
        ids.add(step["id"])
        if op in _PRODUCERS:
            producers.add(step["id"])


def _read_plan(ws: Workspace, plan: str) -> tuple[bytes, list[dict]]:
    parts = _parts(plan)
    if len(parts) != 1 or _private(plan) or not plan.endswith(".json") or not plan[:-5].strip():
        raise KnackError("Choose one visible top-level NAME.json file in the workspace.")
    raw = ws.load(plan)
    if len(raw) > 64 * 1024:
        raise KnackError("Keep the experiment plan within 64 KiB.")
    try:
        spec = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError):
        raise KnackError(
            "Save valid UTF-8 JSON with no duplicate keys or nonfinite numbers."
        ) from None
    if not isinstance(spec, dict) or set(spec) != {"format", "steps"} or spec["format"] != _FORMAT:
        raise KnackError('Use only "format": "knack-run-v1" and a "steps" array at the top level.')
    steps = spec["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        raise KnackError("Provide between 1 and 12 experiment steps.")
    ids: set[str] = set()
    producers: set[str] = set()
    for number, step in enumerate(steps, 1):
        try:
            _check_step(step, ids, producers)
        except KnackError as exc:
            raise KnackError(f"Step {number}: {exc}") from None
    return raw, steps


def _select(value: dict, keys: tuple[str, ...]) -> dict:
    return {key: value[key] for key in keys if key in value}


def _summary(result: dict, op: str) -> dict:
    # These workflows also return category-keyed counts and, for the demo, mistake text.
    summary = _select(
        result,
        (
            "status",
            "name",
            "version",
            "parent_version",
            "activation",
            "recipe",
            "min_f1",
            "split",
            "rows",
            "tested",
            "seen",
            "duplicates",
            "unlabeled",
            "excluded_unlabeled",
            "human_reviewed",
            "needs_review",
            "model_bytes",
            "repeats",
            "auto_accuracy",
            "report",
            "file",
            "folder",
        ),
    )
    if result.get("test") is not None:
        summary["test"] = _select(result["test"], _METRICS)
    if op == "fine_tune" and "comparison" in result:
        summary["comparison"] = {
            stage: {
                side: _select(result["comparison"][stage][side], _METRICS)
                for side in ("before", "after")
            }
            for stage in ("validation", "holdout")
            if stage in result["comparison"]
        }
    if op == "benchmark":
        summary["models"] = [
            _select(
                model,
                (
                    "name",
                    "version",
                    "recipe",
                    "model_bytes",
                    "auto_accuracy",
                    "median_batch_ms",
                    "items_per_second",
                    *_METRICS,
                ),
            )
            for model in result["models"]
        ]
    if op == "run":
        summary["auto_sorted"] = result["rows"] - result["needs_review"]
    return summary


def _execute(ws: Workspace, step: dict, versions: dict[str, str], entry: dict) -> dict:
    args = dict(step)
    op = args.pop("op")
    args.pop("id", None)
    refs = args.pop("models", None)
    if "model" in args:
        refs = [args.pop("model")]
    if refs is not None:
        pins = [versions[ref[1:]] if ref.startswith("@") else ref for ref in refs]
        entry["models_used"] = pins
        if op == "benchmark":
            args["models"] = pins
        else:
            args["name"], args["version"] = pins[0].split("@")
    if op == "train":
        args.setdefault("backend", "builtin")
        args["stage_only"] = True
    if op in {"benchmark", "assess", "evaluate_prompt"}:
        for key in _LIMITS:
            args.pop(key, None)
    if op == "evaluate_prompt":
        return system_one.decide(ws, evaluate=True, **args)
    actions = {
        "train": workflow.fit_and_evaluate,
        "fine_tune": tuning.fine_tune,
        "assess": workflow.assess_saved,
        "benchmark": benchmark.compare,
        "run": workflow.run_saved,
    }
    return actions[op](ws, **args)


def _failure(step: dict, result: dict) -> str | None:
    op = step["op"]
    if op in _PRODUCERS and result.get("status") != "saved":
        if result.get("status") == "target_missed":
            return f"{result['reason']} No new model saved; check the evaluation report."
        if result.get("status") == "more_labels_needed":
            return result["next"]
        return "No new model was saved. Check the labeled inputs and training recipe."
    if op in {"assess", "benchmark", "evaluate_prompt"}:
        scores = result["models"] if op == "benchmark" else [result["test"]]
        if any(
            not math.isfinite(score["macro_f1"]) or score["macro_f1"] < step.get("min_f1", 0)
            for score in scores
        ):
            return "Minimum macro F1 missed. Check the evidence before changing inputs or models."
        if any(score["auto_errors"] > step.get("max_auto_errors", math.inf) for score in scores):
            return "Too many errors without review. Check the evaluation report."
        if any(score["review_rate"] > step.get("max_review_rate", 1) for score in scores):
            return "Too many examples needed review. Check the evaluation report."
    return None


def run(ws: Workspace, plan: str) -> dict:
    """Preflight a local plan; execute in order and save an aggregate result for this run."""
    raw, steps = _read_plan(ws, plan)
    path = f"{RESULTS}/experiment-{stamp()}.json"
    versions: dict[str, str] = {}
    evidence: list[dict] = []
    status = "completed"
    for number, step in enumerate(steps, 1):
        entry = {"step": number, **_select(step, ("op", "id"))}
        evidence.append(entry)
        try:
            result = _execute(ws, step, versions, entry)
            entry["result"] = _summary(result, step["op"])
            reason = _failure(step, result)
            if reason is None and step["op"] in _PRODUCERS and "id" in step:
                versions[step["id"]] = f"{result['name']}@{result['version']}"
        except KnackError as exc:
            reason = str(exc)
        except Exception:
            reason = (
                "The operation failed. Check the local inputs, model files and recipe installation."
            )
        if reason is not None:
            entry.update(status="failed", reason=reason)
            status = "stopped"
            break
        entry["status"] = "completed"
    report = {
        "format": "knack-run-report-v1",
        "status": status,
        "spec_sha256": hashlib.sha256(raw).hexdigest(),
        "steps": evidence,
        "report": path,
    }
    try:
        ws.save(path, encode(report))
    except KnackError:
        raise KnackError(
            "Could not write experiment evidence. Check access to Knack Results and free space; "
            "earlier outputs may already exist."
        ) from None
    return report
