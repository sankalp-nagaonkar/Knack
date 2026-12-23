"""Offline dataset discovery, projection, credential boundaries and fresh assessment."""

import json
import os
import subprocess
import sys
from importlib.util import find_spec

import pytest

from knack import benchmark, cli, datasets, experiments, hf_datasets, sources, workflow
from knack.errors import KnackError
from knack.files import Workspace


@pytest.fixture
def hub(monkeypatch, tmp_path):
    replies = []
    metadata = {"license": "cc-by-4.0", "gated": False, "class_labels": {"kind": ["a", "b", "c"]}}
    monkeypatch.setattr(hf_datasets, "inspect_dataset", lambda *a, **kw: metadata)
    monkeypatch.setattr(hf_datasets, "download", lambda *a, **kw: replies.pop(0))
    ws = Workspace(tmp_path)

    def connect(path="train.csv", **kwargs):
        opts = {
            "text_column": "sentence",
            "label_column": "kind",
            "approved": True,
            "usage": "train",
            "select": [["b", "Green"], ["a", "Orange"]],
        }
        return datasets.import_dataset(
            ws, "example/corpus", "a" * 40, path, "cc-by-4.0", **(opts | kwargs)
        )

    return ws, metadata, replies, connect


def test_private_task_never_sent_by_default(monkeypatch):
    calls = []
    monkeypatch.setenv("HF_TOKEN", "never_implicit")
    monkeypatch.setattr(hf_datasets, "search", lambda *a, **kw: calls.append((a, kw)) or [])
    monkeypatch.setattr(hf_datasets, "inspect_dataset", lambda *a, **kw: pytest.fail("network"))
    result = datasets.find("CONFIDENTIAL send card requests to the refund team")
    assert result["bundled"][0]["source"] == sources.HISTORY
    assert "CONFIDENTIAL" not in json.dumps(result)
    for query in ("name@example.org", "./private/messages.csv", "hf_abcdefghij", "123456789"):
        with pytest.raises(KnackError):
            datasets.find(query, True)
    with pytest.raises(KnackError, match="Approve"):
        datasets.inspect("ID", "revision")
    for flag in ("false", 1, None):
        with pytest.raises(KnackError, match="explicitly"):
            datasets.find("banking77", flag)
    with pytest.raises(KnackError, match="public topic"):
        datasets.find("customer_notes.csv", True)
    assert not calls
    assert datasets.find("banking77", True)["online"]
    assert calls == [(("banking77",), {"limit": 5, "token": None})]


def test_local_token_is_opt_in_and_never_printed(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf_fake_only")
    seen = []

    def search(query, limit, token):
        seen.append(token)
        return []

    monkeypatch.setattr(hf_datasets, "search", search)
    monkeypatch.setattr(sys, "argv", ["knack", "datasets", "banking77", "--online"])
    assert cli.main() == 0
    sys.argv.append("--use-hf-token")
    assert cli.main() == 0 and seen == [None, "hf_fake_only"]
    out, err = capsys.readouterr()
    assert "hf_fake" not in out + err
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit):
        cli.main()
    assert "settings/tokens" in capsys.readouterr().err


def test_no_download_until_consent_and_split_checked(hub, monkeypatch):
    ws, meta, _, connect = hub
    monkeypatch.setattr(
        hf_datasets, "inspect_dataset", lambda *a, **kw: pytest.fail("unexpected network")
    )
    with pytest.raises(KnackError, match="approve-download"):
        connect(approved=False)
    for name in (
        "test.jsonl",
        "data/test-001.parquet",
        "dev/reviews.csv",
        "val.tsv",
        "dev_test.csv",
    ):
        with pytest.raises(KnackError, match="training file"):
            connect(name)
    assert ws.children(".knack/datasets") == []


def test_permission_and_gated_help_before_data(hub):
    ws, meta, _, connect = hub
    meta["license"] = None
    with pytest.raises(KnackError, match="License"):
        connect()
    meta.update(license="cc-by-4.0", gated=True)
    with pytest.raises(KnackError, match="settings/tokens"):
        connect()
    assert ws.children(".knack/datasets") == []


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("train.csv", b'sentence,kind,extra\n"hello, here",1,not_kept\nbye,0,Z\nother,2,C\n'),
        ("train.tsv", b"sentence\tkind\nhello, here\t1\nbye\t0\nother\t2\n"),
        (
            "train.jsonl",
            b'{"sentence":"hello, here","kind":1}\n{"sentence":"bye","kind":0}\n{"sentence":"other","kind":2}\n',
        ),
    ],
)
def test_projection_provenance_and_safe_reuse(hub, tmp_path, name, raw):
    ws, _, replies, connect = hub
    replies.append(raw)
    entry = connect(name)
    handle = entry["source"]
    assert handle in workflow.preview(ws)["sources"]
    record = json.loads(ws.load(entry["metadata"]))
    assert (
        record["kept"] == 2 and record["original_rows"] == 3 and record["sha256"] == entry["sha256"]
    )
    assert sources.resolve(ws, handle).rows == [("hello, here", "Green"), ("bye", "Orange")]
    assert not ws.discover()
    with pytest.raises(KnackError, match="fixed"):
        sources.resolve(ws, handle, text_column="schema")
    with pytest.raises(KnackError, match="scope"):
        sources.resolve(ws, handle, review_scope="reuse")
    with pytest.raises(KnackError, match="approved local file"):
        workflow.fit_and_evaluate(ws, "oops", "No image access", handle, backend="vision")
    data = (tmp_path / entry["metadata"]).with_name("rows.jsonl")
    assert b"not_kept" not in data.read_bytes()
    data.write_bytes(b"changed")
    with pytest.raises(KnackError, match="snapshot changed"):
        workflow.preview(ws, handle)


@pytest.mark.parametrize(
    "raw",
    [
        b"sentence,kind\nA,9\n",
        b"sentence,kind\nA,2\n",
        b"sentence,kind\nA,-1\n",
        b"sentence,kind\nA,unknown\n",
        b"sentence,kind\nSECRET,0,0\n",
    ],
)
def test_invalid_labels_or_selection_do_not_publish(hub, raw):
    ws, _, replies, connect = hub
    replies.append(raw)
    with pytest.raises(KnackError) as err:
        connect()
    assert "SECRET" not in str(err.value) and not ws.children(".knack/datasets")


def test_numeric_class_names_and_exact_column_identity(hub):
    ws, meta, replies, connect = hub
    meta["class_labels"]["kind"] = ["1", "2", "3"]
    replies.append(b'{"sentence":"name","kind":"1"}\n{"sentence":"id","kind":1}\n')
    handle = connect("train.jsonl", select=None)["source"]
    assert sources.resolve(ws, handle).rows == [("name", "1"), ("id", "2")]
    replies.append(b"sentence,kind\na,1\n")
    with pytest.raises(KnackError, match="Ambiguous numeric"):
        connect(select=None)
    for name, raw in [
        ("train.jsonl", b'{"sentence":"a","Kind":0}\n'),
        ("train.csv", b"sentence,Kind\na,0\n"),
    ]:
        replies.append(raw)
        with pytest.raises(KnackError, match="exact dataset"):
            connect(name, select=None)
    meta["columns"] = ["sentence", "kind"]
    with pytest.raises(KnackError, match="exact dataset"):
        connect(label_column="Kind", select=None)


def test_train_and_benchmark_pinned_files_in_script(hub, tmp_path):
    ws, _, replies, connect = hub

    def corpus(batch):
        return (
            "sentence,kind\n"
            + "".join(
                f"{word} {word} {batch} {i},{j}\n"
                for i in range(20)
                for j, word in enumerate(("orange", "green"))
            )
        ).encode()

    replies.extend([corpus("before"), corpus("after")])
    train = connect()["source"]
    test = connect("test.csv", usage="evaluate")["source"]
    assert not workflow.preview(ws, test)["ready_to_try"]
    with pytest.raises(KnackError, match="training split"):
        workflow.fit_and_evaluate(ws, "bad", "Don't use test", test)
    spec = {
        "format": "knack-run-v1",
        "steps": [
            {
                "op": "train",
                "id": "fit",
                "name": "fruit",
                "task": "Fruit routing",
                "source": train,
                "backend": "builtin",
            },
            {
                "op": "benchmark",
                "models": ["@fit"],
                "source": test,
                "repeats": 2,
                "max_auto_errors": 0,
            },
        ],
    }
    ws.save("fruit.json", sources.encode(spec))
    report = experiments.run(ws, "fruit.json")
    assert report["status"] == "completed" and report["steps"][1]["result"]["tested"] == 40
    fit = report["steps"][0]["result"]
    assert fit["activation"] == "candidate"
    pin = "fruit@" + fit["version"]
    assert benchmark.compare(ws, test, [pin])["models"][0]["auto_accuracy"] == 1
    with pytest.raises(KnackError, match="No active version"):
        benchmark.compare(ws, test, ["fruit"])
    cmd = [
        sys.executable,
        "-I",
        "-m",
        "knack",
        "--workspace",
        str(tmp_path),
        "experiment",
        "fruit.json",
    ]
    again = json.loads(subprocess.check_output(cmd, cwd=tmp_path, env={"PATH": os.defpath}))
    assert again["status"] == "completed" and again["report"] != report["report"]


@pytest.mark.skipif(find_spec("pyarrow") is None, reason="optional Parquet reader")
def test_real_parquet_worker_rejects_nested_types_and_bad_headers(hub):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ws, _, replies, connect = hub
    for bad in (False, True):
        sink = pa.BufferOutputStream()
        pq.write_table(
            pa.table(
                {"kind": [0, 1], "sentence": ["a", "b"], "ignore": [[1], [2]] if bad else [1, 2]}
            ),
            sink,
        )
        replies.append(sink.getvalue().to_pybytes())
    replies.append(b"not parquet")
    result = connect("train.parquet")
    assert sources.resolve(ws, result["source"]).rows == [("a", "Orange"), ("b", "Green")]
    for _ in range(2):
        with pytest.raises(KnackError, match="Parquet"):
            connect("train.parquet")
