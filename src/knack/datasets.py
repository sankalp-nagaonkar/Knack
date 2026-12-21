"""Discover small labeled resources; only the local operator imports Hub files."""

import hashlib
import json
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from . import hf_datasets, sources
from .errors import KnackError
from .files import Workspace, parse_rows

# Local intents are suggestions, not a substitute for checking actual category definitions.
_TOPICS = {
    "banking77": {"banking", "bank", "card", "cards", "pin", "refund", "refunds", "transfer"},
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
    matches = [name for name, tags in _TOPICS.items() if words & (tags | {name})]
    result = {
        "online": online,
        "suggested_queries": matches or ["text classification"],
        "parquet_installed": find_spec("pyarrow") is not None,
        "bundled": [],
    }
    if "banking77" in matches:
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
            "next": "Use a suitable bundled source, or approve a short public search phrase. No network used.",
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
    raw = hf_datasets.download(repo, revision, path, token=token)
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


def load_dataset(ws: Workspace, source: str) -> tuple[list, str, str, bool]:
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
    return parse_rows(raw, ".jsonl", "text", "label"), digest, origin, record["usage"] != "train"
