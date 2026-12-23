"""Discover small labeled resources; only the local operator imports Hub files."""

import hashlib
import json
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from . import hf_datasets, hf_models, public_data, recipes, sources
from .errors import KnackError
from .files import Workspace, parse_rows

# Local intents are suggestions, not a substitute for checking actual category definitions.
_TOPICS = {
    "sms_spam": {"spam", "sms", "phishing"},
    "emotion": {"emotion", "emotions", "mood"},
    "sentiment": {"sentiment", "positive", "negative", "reviews"},
    "ag_news": {"news", "headlines", "newspaper"},
    "intent": {"intents", "tickets", "intent", "support", "routing"},
}
_AUTH = (
    "Sign in at https://huggingface.co and accept any dataset terms there. "
    "Create a fine-grained read token for this dataset at https://huggingface.co/settings/tokens. "
    "Use --use-hf-token in your own terminal only. Never paste a token into chat."
)
_EVAL_FILE = re.compile(
    r"(?:^|[/_.-])(?:test|dev|val|valid|validation|eval|holdout)(?:$|[/_.-]|[0-9])", re.I
)


def find(query: str, online: bool = False, limit: int = 5, *, token: str | None = None) -> dict:
    """Resolve a task locally first. Only an explicitly approved public phrase goes online."""
    if type(online) is not bool:
        raise KnackError("Approve an online search explicitly, or stay offline.")
    words = set(re.findall("[a-z0-9_]+", query.casefold()))
    if not query.strip() or len(query) > 500 or not query.isprintable():
        raise KnackError("Describe a short sorting task or use public search terms.")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise KnackError("Choose a dataset search limit from 1 to 10.")
    candidates = public_data.suggest(query)[:limit]
    matches = [entry["key"] for entry in candidates if not entry["scope_warning"]]
    matches.extend(name for name, tags in _TOPICS.items() if words & (tags | {name}))
    result = {
        "online": online,
        "suggested_queries": matches or ["text classification"],
        "parquet_installed": find_spec("pyarrow") is not None,
        "bundled": [],
        "public_datasets": candidates,
    }
    if "banking77" in matches and words.intersection(
        {"card", "cards", "pin", "refund", "refunds", "banking77"}
    ):
        result["bundled"].append(
            {
                "source": sources.HISTORY,
                "rows": 443,
                "categories": ["Delivery", "PIN", "Refund"],
                "origin": "PolyAI BANKING77, CC BY 4.0; three categories only",
            }
        )
    if not online:
        return {
            **result,
            "next": (
                "No network used. Check scope and label meanings: word matches are suggestions, "
                "not training choices. Use only the categories you confirm. For another dataset, "
                "approve a short public search phrase."
            ),
        }
    # Do not silently rewrite a user's approved query, send local filenames, or expand it with examples.
    if not hf_datasets.public_phrase(query):
        raise KnackError(
            "Search using public topic words only, not tokens, paths or private details."
        )
    rows = hf_datasets.search(query, limit=limit, token=token)
    rows.sort(
        key=lambda row: (
            row["gated"],
            not row["license"],
            "text-classification" not in row["tasks"],
        )
    )
    return {
        **result,
        "datasets": rows,
        "next": "Inspect a matching revision. Check the actual labels, allowed use and split before importing.",
    }


def inspect(repo: str, revision: str, approved: bool = False, *, token: str | None = None) -> dict:
    if approved is not True:
        raise KnackError("Approve an online lookup of this public dataset ID and revision first.")
    meta = hf_datasets.inspect_dataset(repo, revision, token=token)
    meta["url"] = f"https://huggingface.co/datasets/{repo}/tree/{revision}"
    meta["next"] = (
        _AUTH
        if meta["gated"]
        else (
            "Check the license and how the labels were obtained. Approve one file and its size, "
            "then use the local import-dataset command. Do not fit on test files."
        )
    )
    return meta


def _parquet(raw: bytes, text: str, label: str) -> bytes:
    try:
        with TemporaryDirectory(prefix="knack-columns-") as folder:
            return subprocess.run(
                [sys.executable, "-I", "-m", "knack._parquet", text, label],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=45,
                cwd=folder,
                env={"HOME": folder, "OMP_NUM_THREADS": "1"},
                check=True,
            ).stdout
    except (OSError, subprocess.SubprocessError):
        raise KnackError(
            "Could not read these Parquet columns. Choose a small, flat, trusted text and label table."
        ) from None


def _select(rows, classes, mapping, *, untyped):
    found = set()
    result = []
    for text, label in rows:
        if label is None or label == "" or label in (-1, "-1"):
            if mapping:
                continue
            raise KnackError("This split has missing labels. Choose a labeled file.")
        if classes:
            # A JSON/Parquet string "1" is a name, an integer 1 a zero-based ID.
            # Tables have no type information; never guess between two meanings.
            if untyped and re.fullmatch(r"[0-9]{1,6}", label):
                index = int(label)
                if label not in classes:
                    label = index
                elif index < len(classes) and classes[index] != label:
                    raise KnackError(
                        "Ambiguous numeric category in this table. Use a typed JSONL or Parquet file."
                    )
            if type(label) is int:
                if not 0 <= label < len(classes):
                    raise KnackError("The label index is outside the declared classes.")
                label = classes[label]
            elif label not in classes:
                raise KnackError("The file labels differ from the dataset's declared classes.")
        else:
            label = str(label)
        if mapping:
            if label not in mapping:
                continue
            found.add(label)
            label = mapping[label]
        if len(text) > 16384:
            raise KnackError("Choose messages of at most 16,384 characters.")
        result.append((text, sources.category(label)))
    if not result or found != set(mapping):
        raise KnackError(
            "No matching rows for one or more choices. Check the label names and split."
        )
    return result


def import_dataset(
    ws: Workspace,
    repo: str,
    revision: str,
    path: str,
    license_id: str,
    *,
    text_column: str = "text",
    label_column: str = "label",
    select: list[list[str]] | None = None,
    approved: bool = False,
    usage: str = "evaluate",
    token: str | None = None,
) -> dict:
    """Verify, project and store a named snapshot; no scripts, arbitrary URLs or auto-fit."""
    if approved is not True:
        raise KnackError(
            "Check the terms, verified labels and file size, then add --approve-download."
        )
    if usage not in ("train", "evaluate") or (usage == "train" and _EVAL_FILE.search(path)):
        raise KnackError("Use a training file, not a test, development or validation split.")
    if (
        not text_column
        or not label_column
        or text_column == label_column
        or max(len(text_column), len(label_column)) > 128
    ):
        raise KnackError("Choose two different short text and label column names.")
    mapping = dict(select or [])
    if len(mapping) != len(select or []) or len(mapping) > 100:
        raise KnackError("Choose up to 100 different source labels without duplicates.")
    for value in mapping.values():
        sources.category(value)
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet" and find_spec("pyarrow") is None:
        raise KnackError("Install the optional parquet extra locally before importing this file.")
    meta = hf_datasets.inspect_dataset(repo, revision, token=token)
    if (meta["license"] or "unlisted") != license_id:
        raise KnackError(
            "License does not match. Inspect the revision and confirm your right to use the data."
        )
    if meta["gated"] and not token:
        raise KnackError(_AUTH)
    if meta.get("columns") and not {text_column, label_column}.issubset(meta["columns"]):
        raise KnackError("Match the exact dataset column names, including capitalization.")
    for entry in public_data.catalog().values():
        if entry["id"] == repo and entry["revision"] == revision:
            for split, file in entry["files"].items():
                if path == file["path"]:
                    public_data.verify(entry, split, meta)
    raw = hf_datasets.download(repo, revision, path, token=token, expected=meta)
    if suffix == ".parquet":
        decoded = parse_rows(
            _parquet(raw, text_column, label_column), ".jsonl", "text", "label", hub=True
        )
    else:
        decoded = parse_rows(raw, suffix, text_column, label_column, hub=True)
    classes = meta["class_labels"].get(label_column, [])
    rows = _select(decoded, classes, mapping, untyped=suffix in {".csv", ".tsv"})
    summary = sources.summary(rows)
    payload = b"".join(
        json.dumps({"text": text, "label": label}, ensure_ascii=False).encode() + b"\n"
        for text, label in rows
    )
    if len(payload) > 16 * 1024 * 1024:
        raise KnackError("Choose fewer categories to fit the 16 MiB local snapshot limit.")
    identity = sources.stamp()
    folder = f".knack/datasets/{identity}"
    record = {
        "repo": repo,
        "revision": revision,
        "path": path,
        "license": license_id,
        "usage": usage,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "text_column": text_column,
        "label_column": label_column,
        "class_names": classes,
        "label_map": mapping,
        "original_rows": len(decoded),
        "kept": len(rows),
        "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
    }
    ws.save(f"{folder}/rows.jsonl", payload)
    ws.save(f"{folder}/source.json", sources.encode(record))
    return {
        "source": f"dataset:{identity}",
        "usage": usage,
        "rows": len(rows),
        "categories": len(summary["labels"]),
        "original_rows": len(decoded),
        "metadata": f"{folder}/source.json",
        "sha256": record["sha256"],
    }


def train_public(
    ws: Workspace,
    name: str,
    dataset: str,
    *,
    license_id: str,
    labels: list[str] | None = None,
    all_labels: bool = False,
    approved: bool = False,
    backend: str = recipes.DEFAULT,
    with_test: bool = False,
    min_f1: float = 0.8,
) -> dict:
    """One explicit local command, never an MCP tool. No user task or labels sent."""
    from . import workflow

    if approved is not True:
        raise KnackError(
            "Confirm label origin, license and download size, then add --approve-download."
        )
    key = sources.slug(name)
    entry = public_data.catalog().get(dataset)
    if not entry or license_id != entry["license"]:
        raise KnackError("Choose a listed public dataset key and confirm its exact license.")
    if type(with_test) is not bool or type(all_labels) is not bool:
        raise KnackError("Explicitly select the labels and whether to request a test split.")
    if all_labels == (labels is not None):
        raise KnackError("Choose specific --labels or explicitly use --all-labels, not both.")
    chosen = entry["labels"] if all_labels else labels
    if (
        not isinstance(chosen, list)
        or not 2 <= len(chosen) <= 100
        or not all(label in entry["labels"] for label in chosen)
        or len(set(chosen)) != len(chosen)
    ):
        raise KnackError("Choose at least two different exact label names listed for this dataset.")
    if type(min_f1) not in (float, int) or not 0 <= min_f1 <= 1:
        raise KnackError("Choose a minimum macro F1 between zero and one.")
    if with_test and (
        "test" not in entry["files"]
        or set(chosen).intersection(entry.get("missing_test_labels", []))
    ):
        raise KnackError(
            "There is no separate test file covering all those choices. "
            "Omit --with-test and plan a separate check with fresh labels."
        )

    if backend == recipes.DEFAULT:
        backend = hf_models.select_text(len(chosen))
    if backend != "builtin":
        if backend not in recipes.pretrained_text():
            raise KnackError(
                "Choose a pretrained text recipe or request builtin for public training."
            )
        spec = recipes.recipe(backend)
        if len(chosen) > spec.max_classes:
            raise KnackError(f"Choose at most {spec.max_classes} classes for this recipe.")
        # Check local setup before requesting the dataset.
        hf_models.checkpoint(spec.base)
        if not any(
            e["name"] == spec.base and e["dependencies_present"]
            for e in hf_models.catalog()["engines"]
        ):
            raise KnackError("Install the optional dependencies listed by knack recipes.")

    def snapshot(split: str) -> dict:
        return import_dataset(
            ws,
            entry["id"],
            entry["revision"],
            entry["files"][split]["path"],
            license_id,
            text_column=entry["text_column"],
            label_column=entry["label_column"],
            select=[[label, label] for label in chosen],
            approved=True,
            usage="train" if split == "train" else "evaluate",
        )

    train = snapshot("train")
    fit = workflow.fit_and_evaluate(
        ws,
        key,
        f"Classify text by the selected categories of {entry['id']}.",
        train["source"],
        min_f1=min_f1,
        backend=backend,
        stage_only=True,
    )
    result = {
        "dataset": entry["id"],
        "revision": entry["revision"],
        "license": license_id,
        "labels": chosen,
        "import": train,
        "training": fit,
        "independent_check": "not_run" if with_test else "not_requested",
    }
    if fit["status"] != "saved" or not with_test:
        return result

    # Never consult the independent split for candidate selection. No default changes,
    # even if this second download or assessment fails after a successful internal test.
    try:
        reserved = result["test_import"] = snapshot("test")
        fresh = result["assessment"] = workflow.assess_saved(
            ws, key, reserved["source"], version=fit["version"]
        )
    except KnackError as exc:
        result.update(independent_check="unavailable", reason=str(exc))
    else:
        score = fresh["test"]
        result["independent_check"] = (
            "passed" if score["macro_f1"] >= min_f1 and score["auto_sorted"] else "target_missed"
        )
    return result


def load_dataset(ws: Workspace, source: str) -> tuple[list, str, str, bool, dict | None]:
    identity = sources.check_version(source.removeprefix("dataset:"))
    folder = f".knack/datasets/{identity}"
    record = sources.read_record(ws, f"{folder}/source.json")
    raw = ws.load(f"{folder}/rows.jsonl")
    if hashlib.sha256(raw).hexdigest() != record.get("snapshot_sha256") or record.get(
        "usage"
    ) not in ("train", "evaluate"):
        raise KnackError("The dataset snapshot changed. Import a clean copy.")
    digest = hashlib.sha256(sources.encode(record)).hexdigest()
    origin = f"Hugging Face dataset; local provenance in {folder}/source.json"
    if not isinstance(record.get("path"), str):
        raise KnackError("The dataset source is missing. Import a clean copy.")
    if record["usage"] == "train" and _EVAL_FILE.search(record["path"]):
        raise KnackError("Reserved split marked as training data. Import a clean copy.")
    rows = parse_rows(raw, ".jsonl", "text", "label")
    public = public_data.identify(record, {label for _, label in rows})
    return rows, digest, origin, record["usage"] != "train", public
