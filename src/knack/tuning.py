"""Continue one version of a supervised classifier without touching the parent."""

import math

from . import advanced, assessment, learning, recipes, workflow
from .errors import KnackError
from .files import Workspace
from .sources import encode, slug, stamp


def _split(ws, engine, labels, index, data, check):
    # Apply the same modality and resource limits to update and check rows together.
    batch = advanced.inputs(
        ws, engine, data.rows + (check.rows if check else []), labeled_only=True
    )
    boundary = len(data.rows)
    rows, counts = assessment.fresh_rows(
        labels, index, batch.rows[:boundary], require_all=check is None
    )
    if check is None:
        grouped, _ = learning._prepare(rows)
        update, validation, test = learning._split(grouped)
    else:
        # A repeated input can be excluded from the check only if both files
        # agree about the label. For images, batch rows already use pixel keys.
        proposed = {learning.normalized_key(x): y for x, y in batch.rows[:boundary] if y}
        for text, label in batch.rows[boundary:]:
            if label and proposed.get(learning.normalized_key(text), label) != label:
                raise KnackError(
                    "The update and check disagree on a label. Fix the conflicting rows."
                )
        update = rows
        used = assessment.combine_indexes([index, assessment.index_bytes(rows)])
        fresh, counts["check"] = assessment.fresh_rows(labels, used, batch.rows[boundary:])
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
    return batch, update, validation, test, counts, combined


def fine_tune(
    ws: Workspace,
    name: str,
    source: str,
    version: str | None = None,
    check_source: str | None = None,
    min_f1: float | None = None,
    epochs: int | None = None,
    text_column: str | None = None,
    label_column: str | None = None,
    review_scope: str | None = None,
) -> dict:
    """Fine-tune saved weights on fresh verified labels, compare, then register a child."""
    key = slug(name)
    parent, receipt, config, original = workflow._restore(ws, key, version)
    spec = recipes.ENGINES.get(receipt.get("recipe"))
    if not spec or spec.update_epochs is None:
        raise KnackError(
            "Choose a saved supervised System 1 model or a resumable adapter to fine-tune."
        )
    if epochs is None:
        epochs = spec.update_epochs
    if type(epochs) is not int or not 1 <= epochs <= spec.max_update_epochs:
        raise KnackError(f"Use 1 to {spec.max_update_epochs} fine-tuning epochs.")
    if min_f1 is None:
        min_f1 = receipt.get("min_f1", 0.8)
    if not math.isfinite(min_f1) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum macro F1 between zero and one.")
    labels = config["labels"]
    index = workflow._index(ws, key, parent, receipt)
    data = workflow._data(ws, spec.key, source, text_column, label_column, review_scope)
    if data.evaluation_only:
        raise KnackError("Use a training split for updates, not a reserved evaluation dataset.")
    check = None
    if check_source is not None:
        columns = (
            (None, None) if check_source.startswith("dataset:") else (text_column, label_column)
        )
        check = workflow._data(ws, spec.key, check_source, *columns)
        if check.evaluation_only:
            raise KnackError(
                "Use a training split for update checks. Reserve evaluation datasets for independent tests."
            )
    batch, update, validation, test, counts, combined = _split(
        ws, spec.key, labels, index, data, check
    )
    candidate, report = advanced.fit_partitions(
        spec,
        config,
        batch,
        update,
        validation,
        test,
        min_f1=min_f1,
        epochs=epochs,
        duplicates=counts["duplicates"],
        parent=original,
    )
    version = stamp()
    result = {
        "name": key,
        "recipe": spec.key,
        "parent_version": parent,
        "min_f1": min_f1,
        "excluded_unlabeled": counts["unlabeled"],
        "data_counts": counts,
        **workflow._evidence(report),
    }
    card = {
        "name": key,
        "version": version,
        "recipe": spec.key,
        "task": config["task"],
        "parent_version": parent,
        "parent_files_sha256": receipt["files"],
        "operation": "fine_tune",
        "epochs": epochs,
        "source": source,
        "fingerprint": data.fingerprint,
        "decision_versions": data.decision_versions,
        "effective_rows_sha256": workflow._sha(encode(batch.rows[: len(data.rows)])),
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
    return workflow._publish(ws, card, result, candidate, config, combined)
