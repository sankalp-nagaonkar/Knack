"""Assess a frozen local classifier on freshly labeled messages."""

from hashlib import sha256

from .errors import KnackError
from .learning import _evaluate, normalized_key
from .predict import _model_parts

_INDEX_HEADER = b"knack-assessment-index-v1\0"
_DIGEST_SIZE = sha256().digest_size
_MAX_INDEX_ROWS = 100_000
_BAD_INDEX = "Invalid assessment index. Restore the index saved with this model."


def _row(row: object) -> tuple[str, str | None]:
    if not isinstance(row, (list, tuple)) or len(row) != 2:
        raise KnackError("Each assessment row needs text and an optional label.")
    text, label = row
    if (
        not isinstance(text, str)
        or not text.strip()
        or (label is not None and not isinstance(label, str))
    ):
        raise KnackError("Provide nonblank text and use text or no value for the label.")
    return text, (label.strip() or None) if label is not None else None


def _key_digest(text: str) -> bytes:
    return sha256(normalized_key(text).encode("utf-8", errors="surrogatepass")).digest()


def index_bytes(examples: list[tuple[str, str]]) -> bytes:
    """Index all labeled input to fit, not just the model's training split."""
    if not isinstance(examples, list) or not 1 <= len(examples) <= _MAX_INDEX_ROWS:
        raise KnackError("Provide between 1 and 100,000 labeled rows to build the index.")
    keys = set()
    for row in examples:
        text, label = _row(row)
        if label is None:
            raise KnackError("Only labeled examples used during fitting belong in the index.")
        keys.add(_key_digest(text))
    return _encode_keys(keys)


def _encode_keys(keys: set[bytes]) -> bytes:
    if not 1 <= len(keys) <= _MAX_INDEX_ROWS:
        raise KnackError("A model's combined history must cover 1 to 100,000 unique examples.")
    body = _INDEX_HEADER + b"".join(sorted(keys))
    return body + sha256(body).digest()


def _read_index(index: bytes) -> set[bytes]:
    if not isinstance(index, bytes) or not index.startswith(_INDEX_HEADER):
        raise KnackError(_BAD_INDEX)
    size = len(index) - len(_INDEX_HEADER) - _DIGEST_SIZE
    count, remainder = divmod(size, _DIGEST_SIZE)
    if remainder or not 1 <= count <= _MAX_INDEX_ROWS:
        raise KnackError(_BAD_INDEX)
    body, checksum = index[:-_DIGEST_SIZE], index[-_DIGEST_SIZE:]
    if sha256(body).digest() != checksum:
        raise KnackError(_BAD_INDEX)
    keys = set()
    previous = b""
    for offset in range(len(_INDEX_HEADER), len(body), _DIGEST_SIZE):
        key = body[offset : offset + _DIGEST_SIZE]
        if key <= previous:
            raise KnackError(_BAD_INDEX)
        keys.add(key)
        previous = key
    return keys


def combine_indexes(indexes: list[bytes]) -> bytes:
    """Exclude all earlier fitting and evaluation inputs, even after repeated updates."""
    keys = set()
    for index in indexes:
        keys.update(_read_index(index))
    return _encode_keys(keys)


def fresh_rows(
    labels: list[str],
    index: bytes | list[bytes],
    rows: list[tuple[str, str | None]],
    *,
    require_all: bool = True,
) -> tuple[list[tuple[str, str]], dict]:
    """Select unique unseen labels. Only an update with a separate check may omit classes."""
    # A comparison can span up to five valid histories. Do not store their union as
    # a single model index or relax the per-model bound for continued training.
    indexes = index if isinstance(index, list) else [index]
    if not 1 <= len(indexes) <= 5:
        raise KnackError("Compare one to five saved histories.")
    fitted_keys = set()
    for prior_index in indexes:
        fitted_keys.update(_read_index(prior_index))
    known = set(labels)
    if not isinstance(rows, list):
        raise KnackError("Provide a list of assessment rows.")
    labels_by_key: dict[bytes, str] = {}
    coverage: set[str] = set()
    tests: list[tuple[str, str]] = []
    duplicates = seen = unlabeled = 0
    for row in rows:
        text, label = _row(row)
        if label is None:
            unlabeled += 1
            continue
        if label not in known:
            raise KnackError("Use only categories from the saved model for assessment labels.")
        key = _key_digest(text)
        prior = labels_by_key.get(key)
        if prior is not None and prior != label:
            raise KnackError("The same normalized text has different assessment labels. Fix them.")
        labels_by_key[key] = label
        if key in fitted_keys:
            seen += 1
        elif prior is not None:
            duplicates += 1
        else:
            tests.append((text, label))
            coverage.add(label)
    if not tests:
        raise KnackError("Provide fresh labeled messages not used during fitting.")
    if require_all and coverage != known:
        raise KnackError("Provide at least one unseen labeled message for every model category.")
    return tests, {
        "rows": len(rows),
        "tested": len(tests),
        "duplicates": duplicates,
        "seen": seen,
        "unlabeled": unlabeled,
    }


def summary(counts: dict, test: dict) -> dict:
    auto_sorted = test["auto_sorted"]
    return {
        **counts,
        "test": test,
        "auto_accuracy": (auto_sorted - test["auto_errors"]) / auto_sorted if auto_sorted else None,
    }


def assess(model: dict, index: bytes, rows: list[tuple[str, str | None]]) -> dict:
    labels, *_ = _model_parts(model)
    tests, counts = fresh_rows(labels, index, rows)
    return summary(counts, _evaluate(model, tests))
