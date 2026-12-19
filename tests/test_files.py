import csv
import io
import os
from pathlib import Path

import pytest

from knack import files
from knack.errors import KnackError
from knack.files import Workspace, csv_bytes


def test_discovers_nested_inputs_not_outputs_or_links(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("team/subfolder/A.TSV", b"body\nhello\n")
    workspace.save("z.jsonl", b'{"text":"hello"}\n')
    workspace.save("other.json", b"{}")
    workspace.save(".hidden.txt", b"hidden")
    workspace.save("team/.hidden/input.txt", b"hidden")
    workspace.save(".knack/models/foo/messages.csv", b"text\nhello\n")
    workspace.save("Knack Results/messages.csv", b"text\nhello\n")
    workspace.save("team/kNaCk ReSuLtS/nested.txt", b"hidden")
    (tmp_path / "linked.txt").symlink_to(tmp_path / "z.jsonl")
    (tmp_path / "linked-dir").symlink_to(tmp_path / "team", target_is_directory=True)
    os.mkfifo(tmp_path / "pipe.txt")
    assert workspace.discover() == ["team/subfolder/A.TSV", "z.jsonl"]
    assert workspace.read("team/subfolder/A.TSV") == [("hello", None)]
    for name in (
        ".hidden.txt",
        "team/.hidden/input.txt",
        ".knack/models/foo/messages.csv",
        "Knack Results/messages.csv",
        "team/kNaCk ReSuLtS/nested.txt",
        "other.json",
    ):
        with pytest.raises(KnackError, match="visible"):
            workspace.read(name)


def test_parse_tables_with_aliases_overrides_and_multiline(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    csv_data = '\ufeffMessage_Body,Category\r\n\r\n"First\r\n\r\nsecond, with ""quotes""",  work  \r\n Unlabeled , \r\n'
    workspace.save("labeled.csv", csv_data.encode())
    assert workspace.read("labeled.csv") == [
        ('First\r\n\r\nsecond, with "quotes"', "work"),
        (" Unlabeled ", None),
    ]
    workspace.save("custom.tsv", b'Customer Note\tQueue\n"a\tb"\tpriority\n')
    assert workspace.read("custom.tsv", text_column="customer note", label_column="Queue") == [
        ("a\tb", "priority")
    ]
    with pytest.raises(KnackError, match="Missing text column"):
        workspace.read("custom.tsv")


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (b"", "header"),
        (b"text,text\nSECRET,x\n", "unique"),
        (b"body,message\nSECRET,x\n", "Ambiguous"),
        (b"text,label\nvalid,x\nSECRET\n", "wrong width"),
        (b"text,label\nSECRET,x,extra\n", "wrong width"),
        (b'text,label\n"SECRET,x\n', "quoting"),
        (b'text,label\nSE"CRET,x\n', "quoting"),
        (b'text,label\n"SECRET"x,x\n', "quoting"),
        (b'text,label\n"",SECRET\n', "nonblank"),
        (b"text,label\n,\n", "nonblank"),
        (b"text,label\nSECRET\xff,\n", "UTF-8"),
    ],
)
def test_bad_tables_never_return_partial_data(tmp_path: Path, data: bytes, error: str) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("SECRET.csv", data)
    with pytest.raises(KnackError, match=error) as caught:
        workspace.read("SECRET.csv")
    assert "SECRET" not in str(caught.value)
    assert str(tmp_path) not in str(caught.value)


def test_plain_text_and_jsonl(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("lines.txt", "\ufeffFirst\r\n\t\r\n second \rHello, 世界\n".encode())
    assert workspace.read("lines.txt") == [
        ("First", None),
        (" second ", None),
        ("Hello, 世界", None),
    ]
    with pytest.raises(KnackError, match="without columns"):
        workspace.read("lines.txt", text_column="text")
    workspace.save(
        "records.jsonl",
        b'{"message":"two\\nlines","intent":"work"}\n\n'
        b'{"message":"no label"}\n{"message":"blank","intent":null}\n'
        b'{"message":"empty","intent":" "}\n',
    )
    assert workspace.read("records.jsonl") == [
        ("two\nlines", "work"),
        ("no label", None),
        ("blank", None),
        ("empty", None),
    ]
    workspace.save("custom.jsonl", b'{"Note":"support","Kind":"help"}\n')
    assert workspace.read("custom.jsonl", text_column="Note", label_column="Kind") == [
        ("support", "help")
    ]
    with pytest.raises(KnackError, match="Missing label column"):
        workspace.read("records.jsonl", label_column="intent")


@pytest.mark.parametrize(
    "bad_line",
    [
        b'{"text":SECRET}',
        b'["SECRET"]',
        b'{"other":"SECRET"}',
        b'{"text":0}',
        b'{"text":"SECRET","label":[]}',
        b'{"text":"SECRET","text":"repeated"}',
        b'{"text":"SECRET","score":NaN}',
        b'{"text":"\\ud801"}',
        b'{"text":" "}',
    ],
)
def test_bad_jsonl_records_are_redacted(tmp_path: Path, bad_line: bytes) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("SECRET.jsonl", b'{"text":"valid"}\n' + bad_line + b"\n")
    with pytest.raises(KnackError, match=r"[Ll]ine 2") as caught:
        workspace.read("SECRET.jsonl")
    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize(
    "name",
    [
        "/etc/test.txt",
        "../test.txt",
        "a/../test.txt",
        "a//test.txt",
        "a/./test.txt",
        "a/test.txt/",
        "a\\test.txt",
        "C:test.txt",
        "",
        "a\0.txt",
    ],
)
def test_rejects_unsafe_relative_paths(tmp_path: Path, name: str) -> None:
    workspace = Workspace(tmp_path)
    for operation in (workspace.load, workspace.read, lambda n: workspace.save(n, b"data")):
        with pytest.raises(KnackError, match="relative"):
            operation(name)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("prefix", ["line\nbreak", "tab\tkey", "\x1b[31mcolor", "\u202ereversed"])
def test_nonprintable_paths_are_rejected_and_not_listed(tmp_path: Path, prefix: str) -> None:
    workspace = Workspace(tmp_path)
    name = f"{prefix}.txt"
    (tmp_path / name).write_text("not discoverable", encoding="utf-8")
    (tmp_path / prefix).mkdir()
    (tmp_path / prefix / "nested.txt").touch()
    workspace.save("世界.txt", b"visible")
    workspace.save(".knack/models/valid/model.json", b"model")
    (tmp_path / ".knack" / "models" / prefix).mkdir()

    assert workspace.discover() == ["世界.txt"]
    assert workspace.children(".knack/models") == ["valid"]
    for operation in (
        lambda: workspace.read(name),
        lambda: workspace.load(f"{prefix}/nested.txt"),
        lambda: workspace.save(f"{prefix}/new.txt", b"data"),
        lambda: workspace.children(f".knack/models/{prefix}"),
    ):
        with pytest.raises(KnackError, match="printable relative name") as caught:
            operation()
        assert prefix not in str(caught.value)


def test_rejects_overly_broad_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    for root in (tmp_path, Path("/")):
        with pytest.raises(KnackError, match="dedicated subfolder"):
            Workspace(root)


def test_requires_existing_unlinked_root(tmp_path: Path) -> None:
    for bad_root in (
        tmp_path / "missing",
        tmp_path / "file",
        tmp_path / "link",
        tmp_path / "link/sub",
    ):
        (tmp_path / "file").touch()
        (tmp_path / "dir/sub").mkdir(parents=True, exist_ok=True)
        if not (tmp_path / "link").exists():
            (tmp_path / "link").symlink_to(tmp_path / "dir", target_is_directory=True)
        with pytest.raises(KnackError, match="existing workspace"):
            Workspace(bad_root)
    root = tmp_path / "dir"
    workspace = Workspace(root)
    root.rename(tmp_path / "moved")
    root.mkdir()
    with pytest.raises(KnackError, match="moved or changed"):
        workspace.discover()


def test_links_and_fifo_are_not_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    workspace = Workspace(root)
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"private contents")
    (root / "secret_link.txt").symlink_to(secret)
    (root / "dir_link").symlink_to(tmp_path, target_is_directory=True)
    (root / "dangling.txt").symlink_to(tmp_path / "missing.txt")
    os.link(secret, root / "hard.txt")
    os.mkfifo(root / "pipe.txt")
    forbidden = {"secret_link.txt", "dangling.txt", "hard.txt", "pipe.txt"}
    original_open = os.open

    def checked_open(path: str, flags: int, *args: int, dir_fd: int | None = None) -> int:
        assert path not in forbidden
        return original_open(path, flags, *args, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", checked_open)
        for name in sorted(forbidden):
            with pytest.raises(KnackError, match="regular file"):
                workspace.read(name)
    for name in ("dir_link/secret.txt", "dir_link/new.txt", "dangling.txt", "pipe.txt"):
        with pytest.raises(KnackError):
            workspace.load(name)
        with pytest.raises(KnackError):
            workspace.save(name, b"replacement")
    with pytest.raises(KnackError):
        workspace.save("secret_link.txt", b"replacement")
    assert workspace.discover() == []
    assert secret.read_bytes() == b"private contents"
    assert not (tmp_path / "new.txt").exists()
    assert not (tmp_path / "missing.txt").exists()


def test_exclusive_private_artifacts_and_children(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path)
    assert workspace.children(".knack/models") == []
    assert workspace.children("Knack Results/models") == []
    workspace.save("Knack Results/models/zebra/v1/model.json", b"model")
    workspace.save("Knack Results/models/ant/v1/model.json", b"other")
    workspace.save("Knack Results/models/README.txt", b"not a folder")
    workspace.save(".knack/labels/job/review.csv", b"text,label\n")
    link = tmp_path / "Knack Results/models/alias"
    link.symlink_to(tmp_path / "Knack Results/models/ant", target_is_directory=True)
    assert workspace.children("Knack Results/models") == ["ant", "zebra"]
    assert workspace.children("Knack Results/models/zebra") == ["v1"]
    assert workspace.children(".knack/labels") == ["job"]
    for name in ("Knack Results/models/alias", "Knack Results/models/README.txt", "public"):
        with pytest.raises(KnackError):
            workspace.children(name)
    model = "Knack Results/models/zebra/v1/model.json"
    with pytest.raises(KnackError, match="already exists"):
        workspace.save(model, b"replacement")
    assert workspace.load(model) == b"model"
    assert (tmp_path / model).stat().st_mode & 0o077 == 0
    assert (tmp_path / ".knack").stat().st_mode & 0o077 == 0


def test_byte_row_and_traversal_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("rows.txt", b"a\nb\nc\n")
    monkeypatch.setattr(files, "_INPUT_BYTES", 5)
    with pytest.raises(KnackError, match="size limit"):
        workspace.read("rows.txt")
    monkeypatch.setattr(files, "_INPUT_BYTES", 6)
    assert len(workspace.read("rows.txt")) == 3
    monkeypatch.setattr(files, "_MAX_ROWS", 2)
    with pytest.raises(KnackError, match="too many rows"):
        workspace.read("rows.txt")
    monkeypatch.setattr(files, "_ARTIFACT_BYTES", 5)
    with pytest.raises(KnackError, match="size limit"):
        workspace.load("rows.txt")
    with pytest.raises(KnackError, match="size limit"):
        workspace.save("missing/result", b"123456")
    assert not (tmp_path / "missing").exists()
    workspace.save("a/b/deep.txt", b"deep")
    monkeypatch.setattr(files, "_MAX_DEPTH", 2)
    assert workspace.discover() == ["rows.txt"]
    with pytest.raises(KnackError, match="too many folder levels"):
        workspace.read("a/b/deep.txt")
    monkeypatch.setattr(files, "_MAX_ENTRIES", 1)
    with pytest.raises(KnackError, match="Too many workspace entries"):
        workspace.discover()


def test_listing_limits_fail_without_returning_a_partial_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = Workspace(tmp_path)
    workspace.save("one.txt", b"one")
    workspace.save("two.txt", b"two")
    workspace.save(".knack/models/z/v1", b"model")
    workspace.save(".knack/models/a/v1", b"model")
    monkeypatch.setattr(files, "_MAX_INPUTS", 1)
    with pytest.raises(KnackError, match="Too many input files"):
        workspace.discover()
    monkeypatch.setattr(files, "_MAX_ENTRIES", 1)
    with pytest.raises(KnackError, match="Too many entries"):
        workspace.children(".knack/models")


def test_csv_output_neutralizes_formulas_and_preserves_other_cells() -> None:
    dangerous = ["=1+1", "+12", "-1", "@cmd", "\ttext", "\rtext", "\ntext", " \ufeff =1", "＋1"]
    ordinary = ["plain", 'comma, and "quote"', "multi\nline", "世界", ""]
    encoded = csv_bytes(["=header", "text"], [dangerous, ordinary])
    assert list(csv.reader(io.StringIO(encoded.decode(), newline=""))) == [
        ["'=header", "text"],
        ["'" + value for value in dangerous],
        ordinary,
    ]
