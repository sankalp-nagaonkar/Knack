"""Read local text inputs and store private artifacts in an approved folder."""

import csv
import hashlib
import io
import json
import os
import re
import secrets
import stat
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from knack.errors import KnackError

_INPUT_TYPES = {".csv", ".tsv", ".jsonl", ".txt"}
_RESERVED = {".knack", "knack results"}
_TEXT_ALIASES = {"text", "message", "content", "body", "message text", "message body"}
_LABEL_ALIASES = {"label", "category", "class", "tag", "target", "intent", "classification"}
_INPUT_BYTES = 16 * 1024 * 1024
_ARTIFACT_BYTES = 64 * 1024 * 1024
_MAX_ROWS = 100_000
_MAX_DEPTH = 16
_MAX_ENTRIES = 10_000
_MAX_INPUTS = 1_000


def _private(part: str) -> bool:
    return part.startswith(".") or part.casefold() in _RESERVED


def _addressable(part: str) -> bool:
    return (
        part not in {"", ".", ".."} and part.isprintable() and "\\" not in part and ":" not in part
    )


def _parts(name: str) -> list[str]:
    if not isinstance(name, str):
        raise KnackError("Use a relative name inside the workspace.")
    parts = name.split("/")
    if not all(map(_addressable, parts)):
        raise KnackError("Use a printable relative name without dot or parent steps.")
    if len(parts) > _MAX_DEPTH:
        raise KnackError("The workspace name has too many folder levels.")
    return parts


def _directory_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _directory(start: int, parts: list[str], *, create: bool = False) -> Iterator[int]:
    """Walk using only one-component, no-follow operations relative to an open folder."""
    fd = os.dup(start)
    try:
        for part in parts:
            try:
                child = os.open(part, _directory_flags(), dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass  # The following open still verifies it's a real directory.
                child = os.open(part, _directory_flags(), dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _plain_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


class Workspace:
    """An existing, explicitly chosen local folder; paths are relative to it."""

    def __init__(self, root: Path):
        if not (
            os.name == "posix"
            and hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and os.open in os.supports_dir_fd
            and os.scandir in os.supports_fd
        ):
            raise KnackError("Secure workspace access is not supported on this platform.")
        try:
            absolute = root.absolute()
            if absolute.parent == absolute or absolute == Path.home():
                raise KnackError("Choose a dedicated subfolder, not your home or system root.")
            anchor, *self._root_parts = absolute.parts
            if ".." in self._root_parts:
                raise KnackError("Choose an existing workspace folder without parent steps.")
            self._anchor = anchor
            with self._open_root() as fd:
                self._root_identity = _identity(os.fstat(fd))
        except (OSError, ValueError):
            raise KnackError(
                "Choose an existing workspace folder with no symbolic links."
            ) from None

    @contextmanager
    def _open_root(self) -> Iterator[int]:
        fd = os.open(self._anchor, _directory_flags())
        try:
            with _directory(fd, self._root_parts) as root:
                yield root
        finally:
            os.close(fd)

    @contextmanager
    def _root(self) -> Iterator[int]:
        with self._open_root() as fd:
            if _identity(os.fstat(fd)) != self._root_identity:
                raise KnackError("The workspace folder moved or changed; choose it again.")
            yield fd

    def discover(self) -> list[str]:
        """List eligible sources, without following links or entering private folders."""
        found: list[str] = []
        scanned = 0

        def scan(fd: int, parents: list[str]) -> None:
            nonlocal scanned
            with os.scandir(fd) as entries:
                for entry in entries:
                    scanned += 1
                    if scanned > _MAX_ENTRIES:
                        raise KnackError("Too many workspace entries; choose a smaller folder.")
                    if _private(entry.name) or not _addressable(entry.name):
                        continue
                    parts = [*parents, entry.name]
                    if entry.is_dir(follow_symlinks=False):
                        if len(parts) < _MAX_DEPTH:
                            with _directory(fd, [entry.name]) as child:
                                scan(child, parts)
                    elif Path(entry.name).suffix.lower() in _INPUT_TYPES and _plain_file(
                        entry.stat(follow_symlinks=False)
                    ):
                        found.append("/".join(parts))
                        if len(found) > _MAX_INPUTS:
                            raise KnackError("Too many input files; choose a smaller folder.")

        try:
            with self._root() as fd:
                scan(fd, [])
        except OSError:
            raise KnackError("Could not list workspace inputs; check folder access.") from None
        return sorted(found)

    def children(self, name: str) -> list[str]:
        """List the immediate real subdirectory names of a private folder."""
        parts = _parts(name)
        if parts[0].casefold() not in _RESERVED:
            raise KnackError("List subfolders under .knack or Knack Results.")
        found = []
        try:
            with self._root() as root:
                try:
                    with _directory(root, parts) as parent, os.scandir(parent) as entries:
                        for count, entry in enumerate(entries, 1):
                            if count > _MAX_ENTRIES:
                                raise KnackError("Too many entries in the private folder.")
                            if (
                                not entry.name.startswith(".pending-")
                                and _addressable(entry.name)
                                and entry.is_dir(follow_symlinks=False)
                            ):
                                found.append(entry.name)
                except FileNotFoundError:
                    return []
        except (OSError, ValueError):
            raise KnackError("Could not list the private folder; check access and links.") from None
        return sorted(found)

    def _read_bytes(self, parts: list[str], limit: int) -> bytes:
        try:
            with self._root() as root, _directory(root, parts[:-1]) as parent:
                # Check before open; no-follow and nonblocking also protect a raced replacement.
                before = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                if not _plain_file(before):
                    raise KnackError("Choose a regular file without links.")
                fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                with os.fdopen(fd, "rb") as stream:
                    opened = os.fstat(stream.fileno())
                    if not _plain_file(opened) or _identity(before) != _identity(opened):
                        raise KnackError("The file changed while opening it; try again.")
                    if opened.st_size > limit:
                        raise KnackError("The file exceeds the workspace size limit.")
                    data = stream.read(limit + 1)
                    if len(data) > limit:
                        raise KnackError("The file exceeds the workspace size limit.")
                    return data
        except (OSError, ValueError):
            raise KnackError(
                "Could not read the file; check that it is accessible and not linked."
            ) from None

    def read(
        self, source: str, *, text_column: str | None = None, label_column: str | None = None
    ) -> list[tuple[str, str | None]]:
        """Read text and optional human labels from CSV, TSV, JSONL or plain text."""
        return self.read_snapshot(source, text_column=text_column, label_column=label_column)[0]

    def read_snapshot(
        self, source: str, *, text_column: str | None = None, label_column: str | None = None
    ) -> tuple[list[tuple[str, str | None]], str]:
        """Bind the exact file, including headers, to rows parsed from that same read."""
        parts = _parts(source)
        suffix = Path(parts[-1]).suffix.lower()
        if any(_private(part) for part in parts) or suffix not in _INPUT_TYPES:
            raise KnackError("Choose a visible CSV, TSV, JSONL or TXT input outside Knack outputs.")
        if suffix == ".txt" and (text_column is not None or label_column is not None):
            raise KnackError("TXT inputs have one message per line, without columns.")
        raw = self._read_bytes(parts, _INPUT_BYTES)
        return parse_rows(raw, suffix, text_column, label_column), hashlib.sha256(raw).hexdigest()

    def read_image(self, name: str) -> bytes:
        """Read only a visible image selected by an approved local manifest."""
        parts = _parts(name)
        if any(_private(part) for part in parts) or Path(parts[-1]).suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
        }:
            raise KnackError("Use visible PNG or JPEG inputs inside the chosen folder.")
        return self._read_bytes(parts, _INPUT_BYTES)

    def load(self, name: str) -> bytes:
        """Read a private artifact or other file by its relative name."""
        return self._read_bytes(_parts(name), _ARTIFACT_BYTES)

    def publish_record(self, name: str, data: bytes) -> None:
        """Expose a new, single-record version directory only after a complete write."""
        parts = _parts(name)
        if len(parts) < 4 or parts[0] != ".knack" or len(data) > _ARTIFACT_BYTES:
            raise KnackError("Choose a bounded, private version record.")
        pending = ".pending-" + secrets.token_hex(16)
        version, record = parts[-2:]
        try:
            with self._root() as root, _directory(root, parts[:-2], create=True) as parent:
                os.mkdir(pending, mode=0o700, dir_fd=parent)
                # An interrupted write can leave a hidden draft, never a half-visible version.
                with _directory(parent, [pending]) as stage:
                    fd = os.open(
                        record,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=stage,
                    )
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                try:
                    os.stat(version, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    # POSIX directory rename can't replace another completed (nonempty) version.
                    os.rename(pending, version, src_dir_fd=parent, dst_dir_fd=parent)
                else:
                    raise KnackError("The version already exists; choose a new one.")
        except (OSError, ValueError):
            raise KnackError(
                "Could not publish the version; check folder access and free space."
            ) from None

    def save(self, name: str, data: bytes) -> None:
        """Create a new file, refusing to overwrite any existing entry."""
        parts = _parts(name)
        if len(data) > _ARTIFACT_BYTES:
            raise KnackError("The output exceeds the workspace size limit.")
        try:
            with self._root() as root, _directory(root, parts[:-1], create=True) as parent:
                fd = os.open(
                    parts[-1],
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=parent,
                )
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
        except FileExistsError:
            raise KnackError("The output already exists; choose a new name.") from None
        except (OSError, ValueError):
            raise KnackError(
                "Could not save the output; check folder access and free space."
            ) from None


def parse_rows(
    raw: bytes,
    suffix: str,
    text_column: str | None,
    label_column: str | None,
    *,
    hub: bool = False,
) -> list[tuple[str, str | int | None]]:
    """Share strict row parsing between local files and verified in-memory Hub files."""
    if len(raw) > _INPUT_BYTES or suffix not in _INPUT_TYPES:
        raise KnackError("Choose a supported text file up to 16 MiB.")
    try:
        data = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise KnackError("Save the input as UTF-8 and try again.") from None
    with io.StringIO(data, newline="") as lines:
        if suffix in {".csv", ".tsv"}:
            records = _table(
                lines, "," if suffix == ".csv" else "\t", text_column, label_column, hub=hub
            )
        elif suffix == ".jsonl":
            records = _jsonl(lines, text_column, label_column, hub=hub)
        else:
            records = ((line.rstrip("\r\n"), None) for line in lines if line.strip())
        result = []
        for record in records:
            if len(result) >= _MAX_ROWS:
                raise KnackError("The input has too many rows; split it into smaller files.")
            result.append(record)
        return result


def _column_key(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", name.strip().casefold())


def _column(names: list[str], explicit: str | None, *, label: bool, row: int) -> str | None:
    aliases = _LABEL_ALIASES if label else _TEXT_ALIASES
    kind = "label" if label else "text"
    keys = {_column_key(explicit)} if explicit is not None else aliases
    if explicit is not None and explicit in names:
        return explicit
    matches = [name for name in names if _column_key(name) in keys]
    if len(matches) > 1:
        raise KnackError(f"Ambiguous {kind} columns at line {row}; specify the column name.")
    if not matches and (explicit is not None or not label):
        raise KnackError(f"Missing {kind} column at line {row}; check the header or column choice.")
    return matches[0] if matches else None


def _record(text: object, label: object, row: int) -> tuple[str, str | None]:
    if not isinstance(text, str) or not text.strip():
        raise KnackError(f"Line {row} needs a nonblank text message.")
    if label is not None and not isinstance(label, str):
        raise KnackError(f"Line {row} needs a text label or a blank label.")
    try:
        text.encode("utf-8")
        if label is not None:
            label.encode("utf-8")
    except UnicodeEncodeError:
        raise KnackError(f"Line {row} contains invalid Unicode; save the input as UTF-8.") from None
    return text, (label.strip() or None) if label is not None else None


def _table_lines(lines: Iterator[str], delimiter: str) -> Iterator[str]:
    """Reject bare quotes that Python's strict CSV dialect still accepts."""
    quoted = False
    for line_no, line in enumerate(lines, 1):
        # A physically blank line is not a data row; empty quoted fields and
        # delimiter-only rows still count. Preserve blank lines in messages.
        if not quoted and not line.strip() and delimiter not in line:
            yield "\n"
            continue
        at_start = not quoted
        i = 0
        while i < len(line):
            char = line[i]
            if char == '"':
                if quoted:
                    if line[i + 1 : i + 2] == '"':
                        i += 2
                        continue
                    quoted = False
                elif at_start:
                    quoted = True
                else:
                    raise KnackError(f"Invalid quoting in the table at line {line_no}.")
                at_start = False
            elif not quoted:
                at_start = char == delimiter
            i += 1
        yield line


def _table(
    lines: Iterator[str],
    delimiter: str,
    text_column: str | None,
    label_column: str | None,
    *,
    hub: bool = False,
) -> Iterator[tuple[str, str | None]]:
    reader = csv.reader(_table_lines(lines, delimiter), delimiter=delimiter, strict=True)
    try:
        headers = next((row for row in reader if row), None)
        if headers is None:
            raise KnackError("Add a header row with a text column to the table.")
        if hub and (text_column not in headers or label_column not in headers):
            raise KnackError("Match the exact dataset column names, including capitalization.")
        if len(set(headers)) != len(headers):
            raise KnackError("Give each table column a unique name.")
        text_name = _column(headers, text_column, label=False, row=reader.line_num)
        label_name = _column(headers, label_column, label=True, row=reader.line_num)
        if text_name == label_name:
            raise KnackError("Choose different columns for the message and label.")
        assert text_name is not None
        text_idx = headers.index(text_name)
        label_idx = headers.index(label_name) if label_name is not None else None
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers):
                raise KnackError(
                    f"The table row ending at line {reader.line_num} has the wrong width."
                )
            yield _record(
                row[text_idx], row[label_idx] if label_idx is not None else None, reader.line_num
            )
    except csv.Error:
        raise KnackError(
            f"Invalid or oversized table field near line {reader.line_num}; check quoting and length."
        ) from None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _invalid_constant(_: str) -> None:
    raise ValueError


def _jsonl(
    lines: Iterator[str],
    text_column: str | None,
    label_column: str | None,
    *,
    hub: bool = False,
) -> Iterator[tuple[str, str | int | None]]:
    for row, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(
                line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
            )
        except (ValueError, RecursionError):
            raise KnackError(f"Invalid JSON at line {row}; use one JSON object per line.") from None
        if not isinstance(obj, dict):
            raise KnackError(f"Line {row} needs a JSON object containing a message.")
        names = list(obj)
        if hub and (text_column not in names or label_column not in names):
            raise KnackError("Match the exact dataset column names, including capitalization.")
        text_name = _column(names, text_column, label=False, row=row)
        label_name = _column(names, label_column, label=True, row=row)
        if text_name == label_name:
            raise KnackError("Choose different columns for the message and label.")
        assert text_name is not None
        label = obj[label_name] if label_name is not None else None
        if hub and type(label) is int:
            message, _ = _record(obj[text_name], None, row)
            yield message, label
        else:
            yield _record(obj[text_name], label, row)


def _safe_cell(value: str) -> str:
    for char in value:
        if char in "=+-@＝＋－＠\t\r\n":
            return "'" + value
        if not char.isspace() and unicodedata.category(char) not in {"Cc", "Cf"}:
            break
    return value


def csv_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    """Encode UTF-8 CSV and neutralize spreadsheet formulas in every cell."""
    with io.StringIO(newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([_safe_cell(value) for value in headers])
        writer.writerows([_safe_cell(value) for value in row] for row in rows)
        return stream.getvalue().encode("utf-8")
