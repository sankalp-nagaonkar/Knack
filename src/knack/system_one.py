"""Blind human review guided by a frozen, local System 1 decision engine."""

import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import hf_models, learning, sources
from .errors import KnackError
from .files import Workspace, csv_bytes

_REGISTRY = ".knack/decisions"
_OTHER = "Other"


def _settings(task: str, criteria: dict[str, str]) -> dict[str, str]:
    if not task.strip() or len(task) > 200 or not task.isprintable():
        raise KnackError("Describe a single decision in at most 200 plain characters.")
    options = {}
    for name, explanation in criteria.items():
        label = sources.category(name)
        if not explanation.strip() or len(explanation) > 100 or not explanation.isprintable():
            raise KnackError("Give each choice a plain description of 1 to 100 characters.")
        if label.casefold() in {key.casefold() for key in options}:
            raise KnackError("Use distinct choice names.")
        if label.casefold() == "other":
            label = _OTHER
        options[label] = explanation.strip()
    options.setdefault(_OTHER, "None of these, unclear or unrelated")
    if not 3 <= len(options) <= 10:
        raise KnackError("Choose 2 to 9 categories. Other is added for unclear messages.")
    return options


def _score(base: Path, task: str, criteria: dict[str, str], messages: list[str]) -> list[dict]:
    if (
        importlib.util.find_spec("laya") is None
        or not Path(__file__).with_name("_laya.py").is_file()
    ):
        raise KnackError("Start Knack with the optional system1 extra. No labels were guessed.")
    request = {"base": str(base), "task": task, "criteria": criteria, "messages": messages}
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("_laya.py"))],
            input=json.dumps(request).encode(),
            env={
                key: os.environ[key]
                for key in ("PATH", "HOME", "TMPDIR", "LANG")
                if key in os.environ
            },
            capture_output=True,
            check=True,
            timeout=180,
        )
        rows = json.loads(result.stdout)
        if len(rows) != len(messages) or not isinstance(rows, list):
            raise ValueError
        scored = []
        for row in rows:
            if row["collapsed"]:
                raise KnackError(
                    "Laya could not distinguish all options. Shorten their descriptions."
                )
            probabilities = row["probabilities"]
            if (
                set(probabilities) != set(criteria)
                or not all(type(p) in (float, int) and 0 <= p <= 1 for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1, abs_tol=0.001)
            ):
                raise ValueError
            best, second, *_ = sorted(criteria, key=probabilities.get, reverse=True)
            gap = probabilities[best] - probabilities[second]
            # Ranking only. Neither a high score nor a wide gap confirms a label.
            scored.append(
                {
                    "choice": best,
                    "probability": probabilities[best],
                    "gap": gap,
                    "truncated": row["truncated"],
                }
            )
        return scored
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError):
        raise KnackError(
            "Local Laya scoring failed. Check the system1 install, checkpoint and memory."
        ) from None


def list_decisions(ws: Workspace, name: str | None = None) -> dict:
    """List identifiers, not the private prompts, choices or examples."""
    keys = [sources.slug(name)] if name else ws.children(_REGISTRY)
    decisions = []
    for key in keys:
        versions = sorted(ws.children(f"{_REGISTRY}/{sources.slug(key)}"), reverse=True)
        for version in versions if name else versions[:1]:
            decisions.append(
                {
                    "name": key,
                    "version": sources.check_version(version),
                    "latest": version == versions[0],
                }
            )
            if len(decisions) >= 100:
                return {"decisions": decisions, "limit": 100}
    return {"decisions": decisions}


def _task(ws: Workspace, key: str, task: str | None, criteria: dict | None, version: str | None):
    path = f"{_REGISTRY}/{key}"
    reuse = task is None and criteria is None
    if version is not None and not reuse:
        raise KnackError("Choose a saved prompt version or supply a new definition, not both.")
    if reuse:
        versions = ws.children(path)
        if not versions:
            raise KnackError("Supply the task and choice descriptions for a new System 1 review.")
        version = sources.check_version(max(versions) if version is None else version)
        spec = sources.read_record(ws, f"{path}/{version}/task.json")
        digest = spec.pop("sha256", None)
        if digest is not None and hashlib.sha256(sources.encode(spec)).hexdigest() != digest:
            raise KnackError("This decision prompt changed. Restore the original definition.")
        task, criteria = spec["task"], spec["criteria"]
    if task is None or criteria is None:
        raise KnackError("Supply both task and criteria, or neither to reuse a saved decision.")
    options = _settings(task, criteria)
    base, fingerprint = hf_models.checkpoint("laya")
    if reuse and fingerprint != spec["checkpoint"]:
        raise KnackError("The Laya checkpoint changed. Restore it or define a new review task.")
    return (
        base,
        {
            "task": task,
            "criteria": options,
            "checkpoint": fingerprint,
            "engine": "laya",
        },
        version if reuse else None,
    )


def _save(
    ws: Workspace, key: str, spec: dict, version: str | None, *, new_id: str | None = None
) -> dict:
    reuse = version is not None
    if not reuse:
        version = new_id or sources.stamp()
        digest = hashlib.sha256(sources.encode(spec)).hexdigest()
        ws.publish_record(
            f"{_REGISTRY}/{key}/{version}/task.json", sources.encode({**spec, "sha256": digest})
        )
    return {
        "engine": "laya",
        "trained": False,
        "decision_task": key,
        "version": version,
        "reused": reuse,
    }


def decide(
    ws: Workspace,
    name: str,
    source: str,
    task: str | None = None,
    criteria: dict[str, str] | None = None,
    evaluate: bool = False,
    text_column: str | None = None,
    label_column: str | None = None,
    version: str | None = None,
) -> dict:
    """Score a batch without fitting. Optionally compare with independently provided labels."""
    key = sources.slug(name)
    base, spec, version = _task(ws, key, task, criteria, version)
    # Evaluate only an independently supplied, already labeled snapshot. Never
    # compare against decisions gathered from a different guided or text review.
    data = sources.resolve(ws, source, text_column, label_column)
    options = spec["criteria"]
    if len(data.rows) > 500:
        raise KnackError("Use up to 500 messages for each frozen System 1 decision batch.")
    if evaluate:
        if any(label not in options for _, label in data.rows):
            raise KnackError("Provide a verified label from the task for every evaluation row.")
        # This is evaluation, not training: require coverage, not ten examples per label.
        observed = {label for _, label in data.rows}
        if not set(options).difference({_OTHER}).issubset(observed):
            raise KnackError("Include genuine examples for every choice when checking quality.")
        if len({learning.normalized_key(text) for text, _ in data.rows}) != len(data.rows):
            raise KnackError("Remove duplicate messages before checking a frozen System 1 task.")
    start = perf_counter()
    scores = _score(base, spec["task"], options, [text for text, _ in data.rows])
    decisions = [
        {
            "label": row["choice"],
            "score": row["probability"],
            "review": row["choice"] == _OTHER
            or row["truncated"]
            or row["gap"] < 0.20
            or row["probability"] < 0.70,
        }
        for row in scores
    ]
    evidence = {}
    if evaluate:
        test = learning.metrics(sorted(observed), data.rows, decisions, perf_counter() - start)
        evidence = {
            "evaluated": len(data.rows),
            "note": "Scores describe only this file. A few examples cannot establish reliability.",
            "test": {
                k: test[k]
                for k in ("accuracy", "macro_f1", "review_rate", "auto_sorted", "auto_errors")
            },
        }
    path = f"{sources.RESULTS}/decisions-{key}-{sources.stamp()}.csv"
    ws.save(
        path,
        csv_bytes(
            ["row", "message", "action", "suggestion", "score", "truncated"],
            [
                [
                    str(i),
                    text,
                    "review" if decision["review"] else "suggested",
                    decision["label"],
                    f"{decision['score']:.4f}",
                    "yes" if score["truncated"] else "no",
                ]
                for i, ((text, _), decision, score) in enumerate(
                    zip(data.rows, decisions, scores, strict=True), 1
                )
            ],
        ),
    )
    saved = _save(ws, key, spec, version)
    if evaluate:
        evidence["report"] = f"{sources.RESULTS}/prompt-check-{key}-{sources.stamp()}.json"
        ws.save(
            evidence["report"],
            sources.encode(
                {
                    **saved,
                    "prompt_sha256": hashlib.sha256(sources.encode(spec)).hexdigest(),
                    "checkpoint": spec["checkpoint"],
                    "source": source,
                    "input_fingerprint": data.fingerprint,
                    "text_column": text_column,
                    "label_column": label_column,
                    "rows": len(data.rows),
                    "test": test,
                }
            ),
        )
    return {
        **saved,
        **evidence,
        "file": path,
        "rows": len(scores),
        "needs_review": sum(bool(d["review"]) for d in decisions),
        "other": sum(d["label"] == _OTHER for d in decisions),
        "next": "These are suggestions, not confirmed labels. Check them locally. No weights changed.",
    }


def review(
    ws: Workspace,
    name: str,
    source: str,
    task: str | None = None,
    criteria: dict[str, str] | None = None,
    count: int = 12,
    text_column: str | None = None,
    label_column: str | None = None,
    version: str | None = None,
) -> dict:
    """Save or reuse a task definition. Never create model weights or human decisions."""
    key = sources.slug(name)
    if not 1 <= count <= 50:
        raise KnackError("Choose 1 to 50 messages to review.")
    if source in (sources.HISTORY, sources.INBOX) or source.startswith("lesson:"):
        raise KnackError("Choose an approved local file with unlabeled messages.")
    base, spec, version = _task(ws, key, task, criteria, version)
    task, options = spec["task"], spec["criteria"]
    scope = version or sources.stamp()
    data = sources.resolve(ws, source, text_column, label_column, review_scope=scope)
    if not set(sources.summary(data.rows)["labels"]).issubset(options):
        raise KnackError("Include all existing categories in your review choices.")
    pending = [i for i, (_, label) in enumerate(data.rows) if label is None]
    if not pending:
        raise KnackError(
            "No unlabeled rows remain. Train on verified decisions or check a fresh file."
        )
    sample = random.SystemRandom().sample(pending, min(len(pending), 2 * count))
    scores = _score(base, task, options, [data.rows[i][0] for i in sample])
    ranked = dict(zip(sample, scores, strict=True))
    random_count = min(len(sample), count // 2)
    chosen = sample[:random_count]
    chosen.extend(
        sorted(
            sample[random_count:],
            key=lambda i: (
                not ranked[i]["truncated"],
                ranked[i]["choice"] != _OTHER,
                ranked[i]["gap"],
            ),
        )[: count - random_count]
    )
    sheet = sources.write_review(ws, data, list(options), chosen, text_column, label_column)
    review_id = sheet["review_id"]
    hints = f"{sources.RESULTS}/suggestions-{review_id}.csv"
    ws.save(
        hints,
        csv_bytes(
            ["row", "suggestion", "score", "margin", "truncated"],
            [
                [
                    str(i + 1),
                    ranked[i]["choice"],
                    f"{ranked[i]['probability']:.4f}",
                    f"{ranked[i]['gap']:.4f}",
                    "yes" if ranked[i]["truncated"] else "no",
                ]
                for i in chosen
            ],
        ),
    )
    return {
        **_save(ws, key, spec, version, new_id=scope),
        "review_scope": scope,
        "status": "needs_human_review",
        "review_id": review_id,
        "file": sheet["file"],
        "suggestions": hints,
        "scored": len(sample),
        "to_review": len(chosen),
        "random": random_count,
        "truncated_in_sheet": sum(bool(ranked[i]["truncated"]) for i in chosen),
        "next": "Fill decision cells yourself before opening suggestions. Import only your own choices. No model was trained.",
    }
