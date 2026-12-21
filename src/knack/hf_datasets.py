"""Small, explicit Hub dataset reads. No SDK, local credentials, cache or dataset code."""

import hashlib
import http.client
import json
import re
from urllib.parse import unquote, urlencode, urlsplit

from .errors import KnackError

_HUB = "huggingface.co"
_CDNS = {
    "us.aws.cdn.hf.co",
    "eu.aws.cdn.hf.co",
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
}
_MAX_FILE = 16 * 1024 * 1024
_MAX_JSON = 2 * 1024 * 1024
_BAD_METADATA = "Unexpected dataset metadata. Check the dataset and pinned revision."
_BAD_REDIRECT = "Unexpected dataset redirect. Check the pinned file on Hugging Face."
_ACCESS = (
    "Dataset access denied. Check the dataset and accept any required terms on Hugging Face. "
    "For gated access use a read token only via the local CLI's HF_TOKEN opt-in, never in chat."
)


def _matches(value: object, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def public_phrase(value: str) -> bool:
    # Backstop only: the person must still approve the exact public words.
    return not re.search(r"(?:hf_[a-z0-9_-]{8,}|@|[\\/:]|\d{7,}|\.[a-z0-9]{1,10}\b)", value, re.I)


def _repo(value: object) -> bool:
    if not isinstance(value, str) or len(value) > 193 or value.count("/") > 1:
        return False
    return all(
        _matches(part, r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
        and not re.search(
            r"hf_[a-z0-9_-]{8,}|\.(?:csv|tsv|jsonl?|parquet|txt|xlsx?|pdf)$", part, re.I
        )
        and not part.endswith((".", "-", ".git"))
        and ".." not in part
        and "--" not in part
        for part in value.split("/")
    )


def _path(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= 256
        and value.count("/") < 16
        and value.lower().endswith((".csv", ".tsv", ".jsonl", ".parquet"))
        and ".." not in value
        and all(_matches(part, r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}") for part in value.split("/"))
    )


def _redirect(location: str, cache_path: str, token: str | None) -> tuple[str, str]:
    # A Git file can redirect to the Hub's exact revision cache; LFS uses signed CDN URLs.
    if not _matches(location, r"[!-~]{1,8192}") or "#" in location or "\\" in location:
        raise KnackError(_BAD_REDIRECT)
    if token and token in unquote(location):
        raise KnackError(_BAD_REDIRECT)
    if location.startswith("/") and not location.startswith("//"):
        location = f"https://{_HUB}{location}"
    url = urlsplit(location)
    if url.scheme != "https" or not url.path.startswith("/") or url.path.startswith("//"):
        raise KnackError(_BAD_REDIRECT)
    # Compare the entire authority: never accept userinfo, ports or arbitrary subdomains.
    if url.netloc == _HUB:
        if url.path != cache_path:
            raise KnackError(_BAD_REDIRECT)
    elif (
        url.netloc not in _CDNS or not _matches(url.path, r"/[A-Za-z0-9_./-]+") or ".." in url.path
    ):
        raise KnackError(_BAD_REDIRECT)
    return url.netloc, url.path + ("?" + url.query if url.query else "")


def _get(target: str, token: str | None, *, limit: int, cache_path: str | None = None) -> bytes:
    if token is not None and not _matches(token, r"[A-Za-z0-9_.-]{1,256}"):
        raise KnackError("Check the local Hugging Face read token. Never paste it in chat.")
    if token and token in unquote(target):
        raise KnackError("Do not include a read token in dataset names, paths or searches.")
    host = _HUB
    try:
        for hop in range(4):
            # Direct HTTPS only: no proxy discovery, netrc, cookies or automatic redirects.
            headers = {"Accept-Encoding": "identity"}
            if token and not hop:
                headers["Authorization"] = f"Bearer {token}"
            connection = http.client.HTTPSConnection(host, timeout=20)
            try:
                connection.request("GET", target, headers=headers)
                with connection.getresponse() as response:
                    if response.status in (401, 403):
                        raise KnackError(_ACCESS)
                    if response.status in (301, 302, 303, 307, 308):
                        if cache_path is None:
                            raise KnackError(_BAD_REDIRECT)
                        host, target = _redirect(response.getheader("Location"), cache_path, token)
                        continue
                    if response.status != 200:
                        raise KnackError(
                            "Hub request failed. Check access and the dataset, then retry."
                        )
                    if response.getheader("Content-Encoding", "identity") != "identity":
                        raise KnackError("Unexpected dataset encoding. Choose another file.")
                    length = response.getheader("Content-Length")
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise KnackError(
                            "Hub response too large. Narrow the search or choose a smaller file."
                        )
                    if length is not None and length != str(len(data)):
                        raise KnackError("Incomplete Hub response. Check the connection and retry.")
                    return data
            finally:
                connection.close()
    except (OSError, http.client.HTTPException, ValueError, OverflowError):
        raise KnackError("Hub request failed. Check the connection and try again.") from None
    raise KnackError(_BAD_REDIRECT)


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise KnackError(_BAD_METADATA)
    return result


def _invalid_number(value: str) -> None:
    raise KnackError(_BAD_METADATA)


def _metadata(target: str, token: str | None) -> object:
    data = _get(target, token, limit=_MAX_JSON)
    try:
        return json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_number
        )
    except (ValueError, RecursionError):
        raise KnackError(_BAD_METADATA) from None


def _check_output(result: list | dict, token: str | None) -> None:
    # Reject reflected bearer tokens even in otherwise well-formed identifier fields.
    if token and token in json.dumps(result):
        raise KnackError(_BAD_METADATA)


def _card(item: dict) -> dict:
    card = item.get("cardData")
    return card if isinstance(card, dict) else {}


def _tags(item: dict, key: str) -> list[str]:
    value = _card(item).get(key, item.get(key))
    tags = item.get("tags")
    candidates = value[:32] if isinstance(value, list) else [value]
    if isinstance(tags, list):
        prefix = key + ":"
        candidates.extend(
            tag[len(prefix) :]
            for tag in tags[:128]
            if isinstance(tag, str) and tag.startswith(prefix)
        )
    return list(
        dict.fromkeys(t for t in candidates if _matches(t, r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,63}"))
    )[:16]


def _license(item: dict) -> str | None:
    # Unlike display hints, a license must not become unambiguous by truncating
    # or dropping a second, unrecognized value. Metadata is already size bounded.
    claims = []
    for source in (item, _card(item)):
        if "license" in source:
            value = source["license"]
            claims.extend(value if isinstance(value, list) else [value])
    tags = item.get("tags")
    if isinstance(tags, list):
        claims.extend(
            tag.removeprefix("license:")
            for tag in tags
            if isinstance(tag, str) and tag.startswith("license:")
        )
    if not claims or not _matches(claims[0], r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,63}"):
        return None
    return claims[0] if all(value == claims[0] for value in claims) else None


def _identity(item: object) -> dict | None:
    if (
        not isinstance(item, dict)
        or not _repo(item.get("id"))
        or not _matches(item.get("sha"), r"[a-f0-9]{40}")
    ):
        return None
    gated = item.get("gated", False)
    if type(gated) is not bool and gated not in ("auto", "manual"):
        return None
    return {
        "id": item["id"],
        "revision": item["sha"],
        "license": _license(item),
        "gated": bool(gated),
    }


def search(query: str, *, limit: int = 5, token: str | None = None) -> list[dict]:
    """Send a short public search phrase; return only bounded identifiers and counts."""
    if (
        not isinstance(query, str)
        or not 1 <= len(query) <= 128
        or not query.isprintable()
        or not query.strip()
        or not public_phrase(query)
    ):
        raise KnackError("Use a short public dataset search phrase (1–128 characters).")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise KnackError("Choose a dataset search limit from 1 to 10.")
    params = urlencode({"search": query.strip(), "limit": limit, "full": "true"})
    items = _metadata("/api/datasets?" + params, token)
    if not isinstance(items, list):
        raise KnackError(_BAD_METADATA)
    _check_output(items, token)
    results = []
    for item in items[:limit]:
        if info := _identity(item):
            downloads = item.get("downloads")
            info.update(
                downloads=downloads if type(downloads) is int and 0 <= downloads < 2**53 else None,
                tasks=list(dict.fromkeys(_tags(item, "task_categories") + _tags(item, "task_ids")))[
                    :16
                ],
                languages=_tags(item, "language"),
            )
            results.append(info)
    return results


def _name(value: object, *, label: bool = False) -> bool:
    # BANKING77 includes a terminal question mark in one class name.
    pattern = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}" + (r"\??" if label else "")
    return _matches(value, pattern) and value not in ("constructor", "prototype")


def _schema(card: dict) -> tuple[list[str], dict[str, list[str]]]:
    info = card.get("dataset_info")
    if isinstance(info, list) and len(info) == 1:
        info = info[0]
    features = info.get("features") if isinstance(info, dict) else None
    if not isinstance(features, list) or len(features) > 64:
        return [], {}
    columns, labels = [], {}
    for feature in features:
        column = feature.get("name") if isinstance(feature, dict) else None
        if not _name(column) or column in columns:
            return [], {}
        columns.append(column)
        dtype = feature.get("dtype")
        spec = dtype.get("class_label") if isinstance(dtype, dict) else None
        names = spec.get("names") if isinstance(spec, dict) else None
        if not isinstance(names, (list, dict)) or not 1 <= len(names) <= 200:
            continue
        # Never skip or reorder individual labels; integer offsets carry meaning.
        if isinstance(names, dict):
            names = [names.get(str(i)) for i in range(len(names))]
        if all(_name(name, label=True) for name in names) and len(set(names)) == len(names):
            labels[column] = names
            if sum(map(len, labels.values())) > 512:
                return [], {}
    return columns, labels


def _files(siblings: object) -> list[dict]:
    if not isinstance(siblings, list) or len(siblings) > 4096:
        raise KnackError(_BAD_METADATA)
    result, seen = [], set()
    for entry in siblings:
        path = entry.get("rfilename") if isinstance(entry, dict) else None
        if not _path(path):
            continue
        if path in seen:
            raise KnackError(_BAD_METADATA)
        seen.add(path)
        size, blob = entry.get("size"), entry.get("blobId")
        if type(size) is not int or not 1 <= size <= _MAX_FILE:
            continue
        sha = None
        if "lfs" in entry:
            lfs = entry["lfs"]
            if not isinstance(lfs, dict) or not _matches(lfs.get("sha256"), r"[a-f0-9]{64}"):
                continue
            lfs_size = lfs.get("size", size)
            if type(lfs_size) is not int or lfs_size != size:
                continue
            sha = lfs["sha256"]
        if not _matches(blob, r"[a-f0-9]{40}"):
            if sha is None:
                continue
            blob = None
        result.append({"path": path, "bytes": size, "sha256": sha, "blob_id": blob})
        if len(result) > 128:
            raise KnackError("Too many dataset files. Choose a smaller dataset.")
    return result


def inspect_dataset(repo: str, revision: str, *, token: str | None = None) -> dict:
    """Inspect an exact commit, exposing only files eligible for download."""
    if not _repo(repo) or not _matches(revision, r"[a-f0-9]{40}"):
        raise KnackError("Use a Hugging Face dataset ID and a full lowercase commit SHA.")
    item = _metadata(f"/api/datasets/{repo}/revision/{revision}?blobs=true", token)
    info = _identity(item)
    if not info or info["id"] != repo or info["revision"] != revision:
        raise KnackError(_BAD_METADATA)
    columns, labels = _schema(_card(item))
    info.update(files=_files(item.get("siblings")), columns=columns, class_labels=labels)
    _check_output(info, token)
    return info


def download(
    repo: str,
    revision: str,
    path: str,
    *,
    token: str | None = None,
    expected: dict | None = None,
) -> bytes:
    """Recheck metadata, then fetch and verify one small data file. Never parse it here."""
    if not _path(path):
        raise KnackError("Choose a relative CSV, TSV, JSONL or Parquet dataset file.")
    info = inspect_dataset(repo, revision, token=token)
    if expected is not None and info != expected:
        raise KnackError("The dataset metadata changed. Inspect the pinned revision again.")
    if info["gated"] and token is None:
        raise KnackError(_ACCESS)
    file = next((row for row in info["files"] if row["path"] == path), None)
    if not file:
        raise KnackError("Choose a listed file with integrity metadata between 1 byte and 16 MiB.")
    data = _get(
        f"/datasets/{repo}/resolve/{revision}/{path}",
        token,
        limit=file["bytes"],
        cache_path=f"/api/resolve-cache/datasets/{repo}/{revision}/{path}",
    )
    if file["sha256"]:
        digest = hashlib.sha256(data)
    else:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode())
        digest.update(data)
    if len(data) != file["bytes"] or digest.hexdigest() != (file["sha256"] or file["blob_id"]):
        raise KnackError("Dataset integrity check failed. Verify the pinned file before retrying.")
    return data
