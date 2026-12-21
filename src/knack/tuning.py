"""Continue one version of a supervised System 1 model without touching the parent."""

import math
from time import perf_counter

from . import advanced, assessment, laya_engine, learning, workflow
from .errors import KnackError
from .files import Workspace
from .sources import encode, resolve, slug, stamp


def _split(ws, labels, index, data, check):
    advanced.inputs(ws, "system1", data.rows)
    rows, counts = assessment.fresh_rows(labels, index, data.rows, require_all=check is None)
    if check is None:
        grouped, _ = learning._prepare(rows)
        update, validation, test = learning._split(grouped)
    else:
        advanced.inputs(ws, "system1", check.rows)
        update = rows
        used = assessment.combine_indexes([index, assessment.index_bytes(rows)])
        fresh, counts["check"] = assessment.fresh_rows(labels, used, check.rows)
        grouped, _ = learning._prepare(fresh)
        validation, test = [], []
        for label in labels:
            ordered = sorted(grouped[label], key=learning._order)
            middle = len(ordered) // 2
            validation.extend((x, label) for x in ordered[:middle])
            test.extend((x, label) for x in ordered[middle:])
    combined = assessment.combine_indexes(
        [index, assessment.index_bytes(update + validation + test)]
    )
    return update, validation, test, counts, combined


def _regression(before, after, stage):
    if after["macro_f1"] < before["macro_f1"]:
        return f"The update reduced macro F1 on {stage} examples."
    if any(after["per_label"][k]["correct"] < v["correct"] for k, v in before["per_label"].items()):
        return f"The update got fewer examples right in a category on {stage} examples."
    if after["auto_errors"] > before["auto_errors"]:
        return f"The update made more errors without review on {stage} examples."
    if after["auto_sorted"] - after["auto_errors"] < before["auto_sorted"] - before["auto_errors"]:
        return f"The update sorted fewer {stage} examples correctly without review."
    return None


def _aggregate(scores):
    return {
        k: scores[k] for k in ("accuracy", "macro_f1", "auto_sorted", "auto_errors", "review_rate")
    }


def fine_tune(
    ws: Workspace,
    name: str,
    source: str,
    version: str | None = None,
    check_source: str | None = None,
    min_f1: float | None = None,
    epochs: int = 4,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    """Fine-tune saved weights on fresh verified labels, compare, then register a child."""
    key = slug(name)
    parent, receipt, config, original = workflow._restore(ws, key, version)
    if receipt.get("recipe") != "system1":
        raise KnackError("Choose a saved supervised System 1 model to fine-tune.")
    if type(epochs) is not int or not 1 <= epochs <= 10:
        raise KnackError("Use 1 to 10 fine-tuning epochs.")
    if min_f1 is None:
        min_f1 = receipt.get("min_f1", 0.8)
    if not math.isfinite(min_f1) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum macro F1 between zero and one.")
    labels = config["labels"]
    index = workflow._index(ws, key, parent, receipt)
    data = resolve(ws, source, text_column, label_column, review_scope=review_scope)
    if data.evaluation_only:
        raise KnackError("Use a training split for updates, not a reserved evaluation dataset.")
    check = None
    if check_source is not None:
        check = (
            resolve(ws, check_source)
            if check_source.startswith("dataset:")
            else resolve(ws, check_source, text_column, label_column)
        )
        if check.evaluation_only:
            raise KnackError(
                "Use a training split for update checks. Reserve evaluation datasets for independent tests."
            )
    update, validation, test, counts, combined = _split(ws, labels, index, data, check)
    start = perf_counter()
    candidate, stats = laya_engine.fine_tune(original, labels, update, epochs=epochs)
    if candidate.get("model.safetensors") == original["model.safetensors"]:
        raise KnackError("No weights changed. Keep the parent and check the new examples.")
    entry = {
        "name": "system1",
        "backend": "system1",
        "training": stats,
        "fit_ms": (perf_counter() - start) * 1000,
        "size_bytes": sum(map(len, candidate.values())),
    }
    report = {
        "test": None,
        "tested": None,
        "selected": None,
        "candidates": [entry],
        "min_f1": min_f1,
        "duplicates": counts["duplicates"],
        "split": {"train": len(update), "validation": len(validation), "test": len(test)},
        "parent": {},
    }
    comparison = {}
    for stage, partition in (("validation", validation), ("holdout", test)):

        def evaluate(weights, rows=partition):
            started = perf_counter()
            decisions = laya_engine.predict_batch(weights, labels, [x for x, _ in rows])
            return learning.metrics(labels, rows, decisions, perf_counter() - started)

        before, after = evaluate(original), evaluate(candidate)
        report["parent"][stage] = before
        comparison[stage] = {"before": _aggregate(before), "after": _aggregate(after)}
        if stage == "validation":
            entry["validation"] = after
        else:
            report.update(tested="system1", test=after)
        if not learning._qualifies(after, min_f1):
            break
        reason = _regression(before, after, stage)
        if reason:
            report["reason"] = reason
            break
    else:
        report["selected"] = "system1"
    version = stamp()
    result = {
        "name": key,
        "recipe": "system1",
        "parent_version": parent,
        "min_f1": min_f1,
        "excluded_unlabeled": counts["unlabeled"],
        "data_counts": counts,
        "comparison": comparison,
        **workflow._evidence(report),
    }
    card = {
        "name": key,
        "version": version,
        "recipe": "system1",
        "task": config["task"],
        "parent_version": parent,
        "parent_files_sha256": receipt["files"],
        "operation": "fine_tune",
        "epochs": epochs,
        "source": source,
        "fingerprint": data.fingerprint,
        "decision_versions": data.decision_versions,
        "effective_rows_sha256": workflow._sha(encode(data.rows)),
        "split_sha256": {
            stage: workflow._sha(encode(rows))
            for stage, rows in (("train", update), ("validation", validation), ("holdout", test))
        },
        "provenance": data.provenance,
        "human_reviewed": data.confirmed,
        "review_scope": review_scope,
        "text_column": text_column,
        "label_column": label_column,
        "check_source": check_source,
        "check_fingerprint": check.fingerprint if check else None,
        "check_provenance": check.provenance if check else None,
        "min_f1": min_f1,
        "data_counts": counts,
        "evaluation": report,
    }
    return workflow._publish(
        ws, card, result, candidate if report["selected"] else None, config, combined
    )
