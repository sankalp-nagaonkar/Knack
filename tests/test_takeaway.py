import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import sys

import pytest

from knack import assessment, sources, workflow
from knack.errors import KnackError
from knack.files import Workspace


def test_export_escapes_hostile_labels_and_embeds_only_intended_content(tmp_path):
    ws = Workspace(tmp_path)
    hostile = "</script><script>alert('oops')</script>"
    name = "secret-category-source.csv"
    rows = [
        [f"Private message with {kind} {n}", label]
        for kind, label in (("book", hostile), ("hat", "日本語"))
        for n in range(14)
    ]
    with (tmp_path / name).open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([["message", "label"], *rows])
    result = workflow.fit_and_evaluate(ws, "local", "HIDDEN INSTRUCTIONS", name, backend="builtin")
    page = ws.load(result["browser"]).decode()
    assert name not in page and "HIDDEN INSTRUCTIONS" not in page and str(tmp_path) not in page
    assert all(message not in page for message, _ in rows)
    assert hostile not in page and page.count("<script") == 2
    data = json.loads(re.search(r'id="sorter">(.*?)</script>', page, re.S)[1])
    assert hostile in data["model"]["labels"] and data["examples"] == []
    assert data["test"]["correct"] == result["split"]["test"]
    assert "default-src 'none'" in page and "unsafe-inline" not in page
    for tag in ("script", "style"):
        text = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S)[1]
        digest = base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()
        assert f"{tag}-src 'sha256-{digest}'" in page


def test_assessment_index_bound_to_model_version_and_legacy_inference(tmp_path):
    ws = Workspace(tmp_path)
    trained = workflow.demo(ws, backend="builtin")["training"]
    name, version = trained["name"], trained["version"]
    index = tmp_path / ".knack" / "indexes" / name / f"{version}.bin"
    original = index.read_bytes()
    seen = sources.sample(sources.HISTORY)[0]
    table = io.StringIO()
    csv.writer(table).writerows(
        [
            ["message", "label"],
            seen,
            ["Reset my pin 991", "PIN"],
            ["RESET MY PIN 991!", "PIN"],
            ["Card delivery 997", "Delivery"],
            ["Can you refund 983", "Refund"],
            ["Unknown", ""],
        ]
    )
    ws.save("audit.csv", table.getvalue().encode())
    check = workflow.assess_saved(ws, name, "audit.csv", version)
    assert [check[x] for x in ("tested", "seen", "duplicates", "unlabeled")] == [3, 1, 1, 1]
    report = json.loads(ws.load(check["report"]))
    assert report["version"] == version and "mistakes" in report["test"]
    assert "991" not in json.dumps(report["test"]["mistakes"])
    assert original == index.read_bytes()
    with pytest.raises(KnackError, match="fresh"):
        workflow.assess_saved(ws, name, sources.HISTORY)
    index.write_bytes(assessment.index_bytes([("A different history", "PIN")]))
    with pytest.raises(KnackError, match="index changed"):
        workflow.assess_saved(ws, name, "audit.csv")
    receipt = tmp_path / ".knack" / "models" / name / version / "receipt.json"
    fields = json.loads(receipt.read_bytes())
    receipt.write_text(json.dumps({k: fields[k] for k in ("bytes", "macro_f1", "sha256")}))
    assert workflow.run_saved(ws, name, sources.INBOX)["rows"] == 12
    with pytest.raises(KnackError, match="older version"):
        workflow.assess_saved(ws, name, "audit.csv")


@pytest.mark.parametrize(
    "name",
    [
        ".hidden.jpg",
        "a/../b.jpg",
        "/a.png",
        "Knack Results/pic.jpg",
        ".knack/pic.png",
        "message.csv",
        "link.png",
        "copy.jpeg",
    ],
)
def test_image_path_uses_workspace_boundary(tmp_path, name):
    original = tmp_path / "a.jpg"
    original.write_bytes(b"not actually a photo")
    (tmp_path / "link.png").symlink_to(original)
    (tmp_path / "copy.jpeg").hardlink_to(original)
    with pytest.raises(KnackError):
        Workspace(tmp_path).read_image(name)


def test_corrections_are_bound_to_columns_headers_and_decision_scope(tmp_path):
    ws = Workspace(tmp_path)
    path = tmp_path / "history.csv"
    path.write_text(
        "message,topic,urgency\n"
        + "".join(f"{kind} sample {i},,\n" for kind in ("hat", "book") for i in range(15))
    )
    sheet = sources.prepare_review(ws, path.name, ["Hat", "Book"], 30, label_column="topic")
    sources.confirm_labels(
        ws, sheet["review_id"], {str(i): "Hat" if i <= 15 else "Book" for i in range(1, 31)}
    )
    scope = sheet["review_scope"]
    assert (
        workflow.preview(ws, path.name, label_column="topic", review_scope=scope)["human_reviewed"]
        == 30
    )
    fresh = sources.prepare_review(ws, path.name, ["Hat", "Book"], 30, label_column="topic")
    assert fresh["review_scope"] != scope
    assert not workflow.preview(
        ws, path.name, label_column="topic", review_scope=fresh["review_scope"]
    )["human_reviewed"]
    assert (
        workflow.fit_and_evaluate(ws, "other", "Other task", path.name, label_column="topic")[
            "status"
        ]
        == "more_labels_needed"
    )
    for col in ("urgency", None):
        result = workflow.fit_and_evaluate(
            ws, "wrong", "Urgent?", path.name, label_column=col, review_scope=scope
        )
        assert result["status"] == "more_labels_needed" and result["human_reviewed"] == 0
    assert (
        workflow.preview(ws, path.name, label_column="topic", review_scope="different")[
            "human_reviewed"
        ]
        == 0
    )
    path.write_text(path.read_text().replace("message,", "body,"))
    assert (
        workflow.preview(ws, path.name, label_column="topic", review_scope=scope)["human_reviewed"]
        == 0
    )


def test_no_text_decisions_or_lesson_paths_can_drive_vision(tmp_path):
    ws = Workspace(tmp_path)
    ws.save("manifest.csv", b"image,label\nnonexistent.png,\n")
    args = dict(
        task="Which image?",
        name="test",
        source="manifest.csv",
        backend="vision",
        text_column="image",
    )
    assert workflow.fit_and_evaluate(ws, **args)["unlabeled"] == 1
    sheet = sources.prepare_review(ws, "manifest.csv", ["Red", "Blue"], text_column="image")
    sources.confirm_labels(ws, sheet["review_id"], {"1": "Red"})
    assert workflow.fit_and_evaluate(ws, **args)["unlabeled"] == 1
    with pytest.raises(KnackError, match="not a lesson or text review"):
        workflow.fit_and_evaluate(ws, review_scope=sheet["review_scope"], **args)
    with pytest.raises(KnackError, match="local file"):
        workflow._data(ws, "vision", "lesson:hidden", None)


def test_quality_failure_explains_all_review(tmp_path):
    ws = Workspace(tmp_path)
    ws.save(
        "rows.csv",
        (
            "message,label\n" + "".join(f"identical message {i},{i % 2}\n" for i in range(30))
        ).encode(),
    )
    result = workflow.fit_and_evaluate(
        ws, "mail", "Which?", "rows.csv", min_f1=0, backend="builtin"
    )
    assert result["status"] == "target_missed" and "Every validation example" in result["reason"]
    assert json.loads(ws.load(result["report"]))["reason"] == result["reason"]


def test_cli_review_import_and_restart(tmp_path):
    def run(*args, success=True):
        result = subprocess.run(
            [sys.executable, "-I", "-m", "knack", "--json", "--workspace", str(tmp_path), *args],
            check=False,
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=30,
        )
        if not success:
            assert result.returncode != 0
            return result.stderr
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    path = tmp_path / "messages.txt"
    original = "\n".join(f"{kind} item {i}" for kind in ("blue", "red") for i in range(14))
    path.write_text(original)
    sheet = run("review", path.name, "blue", "red", "--count", "28")
    file = tmp_path / sheet["file"]
    with file.open(newline="") as stream:
        rows = list(csv.reader(stream))
    for row in rows[1:]:
        row[3] = row[1].split()[0]
    with file.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    assert run("import-review", sheet["review_id"])["human_reviewed"] == 28
    assert run("preview", path.name)["human_reviewed"] == 0
    saved = run(
        "train",
        "colors",
        path.name,
        "--task",
        "What color?",
        "--backend",
        "builtin",
        "--review-scope",
        sheet["review_scope"],
    )
    assert saved["status"] == "saved" and path.read_text() == original
    (tmp_path / "other.csv").write_text("message,label\nred box,red\nblue ribbon,blue\n")
    assert run("assess", "colors", "other.csv")["tested"] == 2
    (tmp_path / "more.txt").write_text("blue pencil\nred sleeve\n")
    check = run("review", "more.txt", "blue", "red")
    sources.confirm_labels(Workspace(tmp_path), check["review_id"], {"1": "blue", "2": "red"})
    assert "fresh labeled" in run("assess", "colors", "more.txt", success=False)
    assert (
        run("assess", "colors", "more.txt", "--review-scope", check["review_scope"])["tested"] == 2
    )
    assert run("run", "colors", "other.csv")["rows"] == 2
    assert run("skills", "gpu memory")["skills"][0]["name"] == "hf-mem"
    assert "approve-download" in run("fetch", "laya", "not-approved", success=False)
    assert "approve-download" in run("export-skills", "not-approved", "all", success=False)
    assert not (tmp_path / "not-approved").exists()
