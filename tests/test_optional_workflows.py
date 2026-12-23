"""Offline CPU workflows. Tiny synthetic bases check mechanics, never pretrained quality."""

import asyncio
import csv
import json
from importlib.util import find_spec

import pytest
from laya_fixture import make_laya
from test_mcp import call, connect
from vision_fixture import make_vision

from knack import advanced, sources, system_one, tuning, workflow
from knack.errors import KnackError
from knack.files import Workspace


def test_frozen_decision_policy_and_blind_review(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    ws.save("incoming.txt", b"CONFIDENTIAL private\ninvoice\ncard\nPIN\n")
    monkeypatch.setattr(system_one.hf_models, "checkpoint", lambda engine: (tmp_path, "a" * 64))

    def scores(base, task, options, messages):
        assert set(options) == {"Invoice", "PIN", "Other"}
        return [
            {
                "choice": "Other" if m == "card" else "PIN",
                "probability": 0.95,
                "gap": 0.02 if m == "invoice" else 0.9,
                "truncated": m.startswith("CONFIDENTIAL"),
            }
            for m in messages
        ]

    monkeypatch.setattr(system_one, "_score", scores)
    result = system_one.decide(
        ws, "mail", "incoming.txt", "Choose a folder", {"PIN": "code", "Invoice": "bill"}
    )
    assert result["needs_review"] == 3 and result["other"] == 1 and not result["trained"]
    assert "CONFIDENTIAL" not in json.dumps(result)
    assert not workflow.list_models(ws)["models"]
    sheet = system_one.review(ws, "mail", "incoming.txt", count=4)
    assert sheet["version"] == result["version"] and sheet["reused"]
    assert sheet["suggestions"] != sheet["file"]
    assert "suggestion" not in ws.load(sheet["file"]).decode()
    with pytest.raises(KnackError, match="Fill"):
        sources.import_review(ws, sheet["review_id"])
    assert workflow.preview(ws, "incoming.txt")["unlabeled"] == 4
    sources.confirm_labels(
        ws, sheet["review_id"], {"1": "Invoice", "2": "PIN", "3": "Other", "4": "PIN"}
    )
    assert workflow.preview(ws, "incoming.txt")["unlabeled"] == 4
    scope = sheet["review_scope"]
    assert scope == sheet["version"]
    assert workflow.preview(ws, "incoming.txt", review_scope=scope)["human_reviewed"] == 4
    assert (
        workflow.fit_and_evaluate(
            ws, "saved", "Pick a folder", "incoming.txt", review_scope=scope, backend="builtin"
        )["human_reviewed"]
        == 4
    )
    with pytest.raises(KnackError, match="verified label"):
        system_one.decide(ws, "mail", "incoming.txt", evaluate=True)
    ws.save("checked.csv", b"message,label\ncard,Invoice\nPIN,PIN\n")
    checked = system_one.decide(ws, "mail", "checked.csv", evaluate=True)
    assert checked["test"]["accuracy"] == 0.5 and checked["evaluated"] == 2
    assert "Invoice" not in json.dumps(checked)
    ws.save("dup.csv", b"message,label\ncard,Invoice\nCARD!,PIN\n")
    with pytest.raises(KnackError, match="duplicate"):
        system_one.decide(ws, "mail", "dup.csv", evaluate=True)
    ws.save("missing.csv", b"message,label\ncard,Invoice\n")
    with pytest.raises(KnackError, match="every choice"):
        system_one.decide(ws, "mail", "missing.csv", evaluate=True)
    another = system_one.review(
        ws, "mail", "incoming.txt", "Another decision", {"PIN": "code", "Invoice": "bill"}
    )
    assert another["to_review"] == 4 and another["review_scope"] != scope
    monkeypatch.setattr(system_one.hf_models, "checkpoint", lambda engine: (tmp_path, "b" * 64))
    with pytest.raises(KnackError, match="changed"):
        system_one.decide(ws, "mail", "incoming.txt")


@pytest.mark.skipif(find_spec("laya") is None, reason="optional system1 extra")
def test_real_decisions_and_supervised_laya_via_stdio_restarts(tmp_path):
    folder = tmp_path / "ws"
    folder.mkdir()
    base = make_laya(tmp_path / "base")
    original = {x: x.read_bytes() for x in base.rglob("*") if x.is_file()}
    (folder / "pending.txt").write_text("CONFIDENTIAL " + "lamp " * 90 + "\nWhere is my order?\n")

    async def exercise():
        env = {"KNACK_LAYA_DIR": str(base)}
        async with connect(folder, env) as session:
            choices = await call(
                session,
                "decide",
                name="trial",
                source="pending.txt",
                task="Choose a category",
                criteria={"Billing": "Invoice payment", "Shipping": "Order delivery"},
            )
            assert choices["needs_review"] >= 1 and not choices["trained"]
            assert (await call(session, "list_models"))["models"] == []
        async with connect(folder, env) as session:
            review = await call(session, "guided_review", name="trial", source="pending.txt")
            assert review["reused"] and review["truncated_in_sheet"] == 1
            assert (await call(session, "preview", source="pending.txt"))["unlabeled"] == 2
            fit = await call(
                session,
                "fit_and_evaluate",
                name="card",
                task="Route card mail",
                source="demo:history",
                backend="system1",
            )
            assert fit["status"] == "saved" and fit["selected"] == "system1"
            assert "browser" not in fit and fit["test"]["macro_f1"] > 0.80
        async with connect(folder) as session:
            result = await call(session, "run_saved", name="card", source="demo:inbox")
            assert result["version"] == fit["version"] and result["rows"] == 12
            (folder / "new.csv").write_text(
                "text,label\nreset pin 888,PIN\nrefund 777,Refund\ncard delivery 666,Delivery\n"
            )
            assert (await call(session, "assess_saved", name="card", source="new.csv"))[
                "tested"
            ] == 3
            (folder / fit["folder"] / "tokenizer" / "tokenizer.json").write_text("{}")
            assert (
                await session.call_tool("run_saved", {"name": "card", "source": "demo:inbox"})
            ).is_error

    asyncio.run(exercise())
    assert all(p.read_bytes() == data for p, data in original.items())


@pytest.mark.skipif(find_spec("peft") is None, reason="optional vision extra")
def test_pretrained_text_default_preserves_privacy_over_stdio(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    base = make_vision(tmp_path / "base")
    (root / "history.csv").write_text(
        "text,label\n"
        + "".join(
            f"{color} message {i},CONFIDENTIAL {color}\n"
            for color in ("red", "blue")
            for i in range(10)
        )
    )

    async def exercise():
        async with connect(
            root, {"KNACK_SMOLVLM_DIR": str(base), "OMP_NUM_THREADS": "2"}
        ) as session:
            # call() checks both response channels, including all validation trials.
            result = await call(
                session, "fit_and_evaluate", name="colors", task="What color?", source="history.csv"
            )
            assert result["recipe"] == "smolvlm-text" and result["reference"] == "frozen_base"
            assert "validation" in result["comparison"] and len(result["search"]["trials"]) <= 3
            assert result["status"] in {"saved", "target_missed"}
        async with connect(root) as session:
            assert not any(row["active"] for row in (await call(session, "list_models"))["models"])

    asyncio.run(exercise())


# Train a test-only starting point on two solid colors to exercise a passing gate.
# These are not the official weights. A separate test checks the random base fails.
def warm(base):
    import io

    import torch
    from PIL import Image
    from safetensors.torch import save_file

    from knack.vision_engine import VisionModel

    colors = ["blue", "red"]
    fixture = VisionModel(base, "What color?", colors)
    backbone = fixture._model.unload()
    fixture._model = backbone.requires_grad_(True)
    opt = torch.optim.AdamW(backbone.parameters(), lr=0.002)
    inputs = []
    for color in colors:
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, "PNG")
        inputs.append(buf.getvalue())
    for _ in range(32):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            torch.stack([fixture._logits(b) for b in inputs]), torch.tensor([0, 1])
        )
        loss.backward()
        opt.step()
    save_file(backbone.state_dict(), base / "model.safetensors")


@pytest.mark.skipif(find_spec("peft") is None, reason="optional vision extra")
def test_real_vision_gate_reload_new_data_and_base_binding(tmp_path, monkeypatch):
    import torch
    from PIL import Image

    torch.set_num_threads(2)
    root = tmp_path / "inputs"
    root.mkdir()
    base = make_vision(tmp_path / "base")
    monkeypatch.setenv("KNACK_SMOLVLM_DIR", str(base))
    ws = Workspace(root)
    table = "image,label\n"
    fresh = "image,label\n"
    for label in ("blue", "red"):
        for n in range(13):
            name = f"{label}{n}.png"
            im = Image.new("RGB", (16, 16), label)
            im.putpixel((n, 1), (0, 5, 0))
            im.save(root / name)
            if n == 12:
                fresh += f"{name},{label}\n"
            else:
                table += f"{name},{label}\n"
    with Image.open(root / "blue0.png") as image:
        image.save(root / "renamed.png", compress_level=0)
    table += "renamed.png,blue\n"
    ws.save("examples.csv", table.encode())
    ws.save("fresh.csv", (fresh + "renamed.png,blue\n").encode())
    batch = advanced.inputs(ws, "vision", [("blue0.png", "blue"), ("renamed.png", "blue")])
    assert batch.rows[0] == batch.rows[1] and len(batch.images) == 1
    kw = {
        "task": "What color?",
        "name": "colors",
        "source": "examples.csv",
        "text_column": "image",
        "backend": "vision",
    }
    rejected = workflow.fit_and_evaluate(ws, **kw)
    assert rejected["status"] == "target_missed" and not workflow.list_models(ws)["models"]
    warm(base)

    async def exercise():
        env = {"KNACK_SMOLVLM_DIR": str(base), "OMP_NUM_THREADS": "2"}
        async with connect(root, env) as session:
            saved = await call(session, "fit_and_evaluate", **kw)
            assert saved["status"] == "saved" and saved["duplicates"] == 1
            assert saved["split"] == {"train": 16, "validation": 4, "test": 4}
            assert saved["activation"] == "candidate" and saved["reference"] == "frozen_base"
            assert saved["comparison"]["holdout"]["after"]["accuracy"] == 1
            await call(session, "use_version", name="colors", version=saved["version"])
            folder = root / saved["folder"]
            assert not (folder / "model.safetensors").exists()
            assert (folder / "adapter_model.safetensors").is_file()
        async with connect(root, env) as session:
            opts = {"name": "colors", "source": "fresh.csv", "text_column": "image"}
            result = await call(session, "run_saved", **opts)
            assert result["rows"] == 3 and result["version"] == saved["version"]
            with (root / result["file"]).open() as stream:
                assert [row["suggested_category"] for row in csv.DictReader(stream)] == [
                    "blue",
                    "red",
                    "blue",
                ]
            evidence = await call(session, "assess_saved", **opts)
            assert evidence["seen"] == 1 and evidence["tested"] == 2
            assert evidence["comparison"]["fresh"]["before"]["accuracy"] == 1
        return folder

    folder = asyncio.run(exercise())
    # Rename a seen image and continue on genuinely distinct pixel identities.
    new_table = "image,label\nrenamed.png,blue\n"
    for label in ("blue", "red"):
        for n in range(10):
            name = f"later-{label}{n}.png"
            im = Image.new("RGB", (16, 16), label)
            im.putpixel((n, 3), (0, 5, 0))
            im.save(root / name)
            new_table += f"{name},{label}\n"
    ws.save("later.csv", (new_table + "missing.png,\n").encode())
    with pytest.raises(KnackError, match="image paths"):
        tuning.fine_tune(
            ws, "colors", "later.csv", text_column="image", review_scope="not-an-image"
        )
    child = tuning.fine_tune(ws, "colors", "later.csv", text_column="image")
    assert child["activation"] == "candidate" and child["reference"] == "parent"
    assert child["data_counts"]["seen"] == 1 and child["excluded_unlabeled"] == 1
    assert child["parent_version"] == folder.name
    assert workflow.list_models(ws)["models"][0]["version"] == folder.name
    assert (
        ws.load(child["folder"] + "/adapter_model.safetensors")
        != (folder / "adapter_model.safetensors").read_bytes()
    )
    assert (
        workflow.run_saved(ws, "colors", "fresh.csv", child["version"], "image")["needs_review"]
        == 0
    )
    config = base / "config.json"
    config.write_bytes(config.read_bytes() + b" ")
    with pytest.raises(KnackError, match="base changed"):
        workflow.run_saved(ws, "colors", "fresh.csv", text_column="image")
    with pytest.raises(KnackError, match="base changed"):
        workflow.use_version(ws, "colors", folder.name)
    assert len(ws.children(".knack/selections/colors")) == 1
    (folder / "adapter_config.json").write_text("{}")
    with pytest.raises(KnackError, match="model has changed"):
        workflow.run_saved(ws, "colors", "fresh.csv", text_column="image")
