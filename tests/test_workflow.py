import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from knack import sources, workflow
from knack.errors import KnackError
from knack.files import Workspace


def test_anonymous_demo_and_real_portable_export(tmp_path):
    ws = Workspace(tmp_path)
    result = workflow.demo(ws, backend="builtin")
    trained = result["training"]
    assert trained["status"] == "saved"
    assert trained["test"]["macro_f1"] >= 0.8
    assert trained["test"]["review_rate"] <= 1
    assert trained["candidates"] >= 2
    card = json.loads(ws.load(trained["report"]))
    assert card["data_credit"]["upstream_license"] == "CC BY 4.0"
    assert card["evaluation"]["split"] == trained["split"]
    batch = result["batch"]
    assert batch["version"] == trained["version"]
    assert sum(batch["sorted"].values()) + batch["needs_review"] == batch["rows"] == 12
    assert len(list(csv.DictReader((tmp_path / batch["file"]).open()))) == 12
    assert workflow.preview(ws)["sources"] == []
    folder = tmp_path / trained["folder"]
    assert (folder / "model.json").stat().st_size == trained["model_bytes"]
    standalone = tmp_path / "on another computer"
    standalone.mkdir()
    for name in ("model.json", "predict.py"):
        shutil.copyfile(folder / name, standalone / name)
    predicted = subprocess.check_output(
        [sys.executable, "-I", "-S", "predict.py", "model.json", "How can I change my PIN?"],
        cwd=standalone,
        text=True,
        timeout=15,
    )
    assert json.loads(predicted)["label"] == "PIN"


def test_fresh_session_and_changed_artifacts(tmp_path):
    def run(*args):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "knack", "--json", "--workspace", str(tmp_path), *args],
                cwd=tmp_path,
                text=True,
                timeout=30,
            )
        )

    first = run("demo", "--backend", "builtin")
    run("use-version", "card-mail", first["training"]["version"])
    second = run("demo", "--backend", "builtin")
    a, b = first["training"], second["training"]
    assert a["version"] != b["version"]
    assert [m["version"] for m in run("models", a["name"])["models"]] == [
        b["version"],
        a["version"],
    ]
    assert a["activation"] == "active" and b["activation"] == "candidate"
    assert second["batch"]["version"] == b["version"]
    assert run("models")["models"][0]["version"] == a["version"]
    assert run("run", b["name"], sources.INBOX)["version"] == a["version"]
    early = run("run", a["name"], sources.INBOX, "--version", a["version"])
    assert early["version"] == a["version"]
    assert early["file"] != first["batch"]["file"]
    assert (tmp_path / early["file"]).read_bytes() == (
        tmp_path / first["batch"]["file"]
    ).read_bytes()
    run("use-version", b["name"], b["version"])
    (tmp_path / b["folder"] / "model.json").write_text("{}")
    with pytest.raises(KnackError, match="changed"):
        workflow.run_saved(Workspace(tmp_path), b["name"], sources.INBOX)


def test_missing_default_allows_listing_but_not_automatic_rollback(tmp_path):
    ws = Workspace(tmp_path)
    first = workflow.demo(ws, "builtin")["training"]
    second = workflow.demo(ws, "builtin")["training"]
    workflow.use_version(ws, first["name"], second["version"])
    shutil.rmtree(tmp_path / workflow.REGISTRY / first["name"] / second["version"])
    other = workflow.fit_and_evaluate(ws, "other", "Sort", sources.HISTORY, backend="builtin")
    with pytest.raises(KnackError, match="selected version is missing"):
        workflow.run_saved(ws, first["name"], sources.INBOX)
    assert {m["version"] for m in workflow.list_models(ws)["models"]} == {
        first["version"],
        other["version"],
    }
    [survivor] = workflow.list_models(ws, first["name"])["models"]
    assert "missing" in survivor["warning"] and not survivor["active"]
    workflow.use_version(ws, first["name"], survivor["version"])
    assert workflow.run_saved(ws, first["name"], sources.INBOX)["version"] == first["version"]


def test_review_workflow_never_trains_on_guesses(tmp_path):
    ws = Workspace(tmp_path)
    messages = [f"Private delivery parcel {i}" for i in range(15)]
    messages += [f"Private payment invoice {i}" for i in range(15)]
    source = tmp_path / "mail.txt"
    original = "\n".join(messages)
    source.write_text(original, encoding="utf-8")
    preview = workflow.preview(ws, source.name)
    assert preview["unlabeled"] == 30
    sheet = sources.prepare_review(ws, source.name, ["Delivery", "Payment"], count=30)
    assert "Private" not in json.dumps([sheet, preview])
    assert len(set(sheet["rows"])) == 30
    failed = workflow.fit_and_evaluate(ws, "Help desk", "Sort customer mail", source.name)
    assert failed["status"] == "more_labels_needed"
    assert workflow.list_models(ws)["models"] == []
    with pytest.raises(KnackError):
        sources.confirm_labels(ws, sheet["review_id"], {"1": "fabricated"})
    with pytest.raises(KnackError):
        sources.confirm_labels(ws, sheet["review_id"], {"0": "Delivery"})
    choices = {row: "Delivery" if int(row) <= 15 else "Payment" for row in sheet["rows"]}
    choices.pop("20")
    choices["1"] = "Payment"
    sources.confirm_labels(ws, sheet["review_id"], choices)
    corrected = sources.confirm_labels(ws, sheet["review_id"], {"1": "Delivery"})
    assert corrected["labels"] == {"Delivery": 15, "Payment": 14}
    assert corrected["unlabeled"] == 1
    saved = workflow.fit_and_evaluate(
        Workspace(tmp_path),
        "Help desk",
        "Sort mail",
        source.name,
        backend="builtin",
        review_scope=sheet["review_scope"],
    )
    assert saved["status"] == "saved" and saved["excluded_unlabeled"] == 1
    assert saved["name"] == "help-desk"
    assert json.loads(ws.load(saved["report"]))["human_reviewed"] == 29
    assert "Private" not in json.dumps(saved)
    assert source.read_text() == original
    source.write_text("different data")
    with pytest.raises(KnackError, match="changed"):
        sources.confirm_labels(ws, sheet["review_id"], {"1": "Delivery"})
    assert (
        workflow.preview(ws, source.name, review_scope=sheet["review_scope"])["human_reviewed"] == 0
    )


def test_lessons_without_an_input_file(tmp_path):
    ws = Workspace(tmp_path)
    for label in ["Shoes", "Hats"]:
        info = sources.add_examples(
            ws, "Shop", [{"text": f"New {label} in style {i}", "label": label} for i in range(16)]
        )
        assert info["source"] == "lesson:shop"
    assert "lesson:shop" in workflow.preview(ws)["sources"]
    assert workflow.preview(ws, "lesson:shop")["ready_to_try"]
    result = workflow.fit_and_evaluate(
        ws, "shop", "Sort products", "lesson:shop", backend="builtin"
    )
    assert result["status"] == "saved"
    ws.save("new.txt", b"New shoes\n%$#\n=1+2\n")
    batch = workflow.run_saved(ws, "shop", "new.txt")
    assert batch["needs_review"] >= 1
    assert "'=1+2" in ws.load(batch["file"]).decode()


def test_preview_counts_normalized_labels_and_keeps_demo_unchanged(tmp_path):
    ws = Workspace(tmp_path)
    ws.save("history.csv", b"text,label\nHello world,a\nHELLO-world!,a\n")
    result = workflow.preview(ws, "history.csv")
    assert result["needed_by_label"] == {"a": 9}
    for source in (sources.HISTORY, sources.INBOX):
        with pytest.raises(KnackError, match="your own local files"):
            sources.prepare_review(ws, source, ["First", "Second"])
    ws.save("large.txt", b"x" * 16385)
    with pytest.raises(KnackError, match="16,384"):
        workflow.preview(ws, "large.txt")


def test_failing_target_publishes_report_not_a_version(tmp_path):
    ws = Workspace(tmp_path)
    data = "text,label\n" + "".join(f"shared words {i},{i % 2}\n" for i in range(50))
    ws.save("history.csv", data.encode())
    result = workflow.fit_and_evaluate(
        ws, "task", "sort messages", "history.csv", 1, backend="builtin"
    )
    assert result["status"] == "target_missed" and "folder" not in result
    assert json.loads(ws.load(result["report"]))["evaluation"]["selected"] is None
    assert not workflow.list_models(ws)["models"]


def test_wrong_input_and_bad_names_fail_safely(tmp_path):
    ws = Workspace(tmp_path)
    for name in ["", "..", "../../escape", ".secret", "A/B", "nul", "a" * 80]:
        with pytest.raises(KnackError):
            workflow.fit_and_evaluate(ws, name, "Sort messages", sources.HISTORY)
    for threshold in [-1, 2, float("nan")]:
        with pytest.raises(KnackError):
            workflow.fit_and_evaluate(ws, "ok", "Sort messages", sources.HISTORY, threshold)
    with pytest.raises(KnackError):
        workflow.run_saved(ws, "unknown", sources.INBOX)
    with pytest.raises(KnackError):
        workflow.fit_and_evaluate(ws, "ok", "Sort messages", sources.INBOX)
    with pytest.raises(KnackError):
        workflow.run_saved(ws, "ok", sources.INBOX, version="../invalid")
    assert not list(Path(tmp_path).iterdir())
