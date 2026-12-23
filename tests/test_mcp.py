"""Exercise real SDK transports in new processes, not Python tool callbacks."""

import asyncio
import csv
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from knack.sources import HISTORY, sample


@asynccontextmanager
async def connect(root: Path, runtime: dict[str, str] | None = None):
    env = {
        "KNACK_WORKSPACE": str(root),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        **(runtime or {}),
    }
    command = sys.executable
    args = ["-m", "knack.server"]
    if folder := os.environ.get("KNACK_TEST_BUNDLE_ROOT"):
        # Use only with our own freshly unpacked, trusted build.
        manifest = json.loads((Path(folder) / "manifest.json").read_text())
        config = manifest["server"]["mcp_config"]
        command = config["command"]
        assert command == "uv"
        args = [arg.replace("${__dirname}", folder) for arg in config["args"]]
        assert config["env"]["KNACK_WORKSPACE"] == "${user_config.workspace}"
        for key in ("UV_CACHE_DIR", "UV_OFFLINE", "UV_PYTHON_INSTALL_DIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    params = StdioServerParameters(command=command, args=args, env=env, cwd=root)
    async with (
        stdio_client(params) as (read, write),
        ClientSession(read, write, read_timeout_seconds=90) as session,
    ):
        hello = await session.initialize()
        assert hello.server_info.name == "knack"
        assert "never invent" in hello.instructions
        yield session


async def call(session, tool, **kwargs):
    reply = await session.call_tool(tool, kwargs)
    assert not reply.is_error, reply.content
    assert isinstance(reply.structured_content, dict)
    assert "CONFIDENTIAL" not in reply.model_dump_json()
    return reply.structured_content


def test_stdio_train_stop_restart_sort(tmp_path):
    folder = tmp_path / "My private folder"
    folder.mkdir()
    original = b"message\nCONFIDENTIAL where is my card?\nCONFIDENTIAL reset my pin\n???\n"
    (folder / "mail.csv").write_bytes(original)

    async def exercise():
        async with connect(folder) as client:
            exposed = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(exposed) == {
                "preview",
                "try_knack",
                "prepare_review",
                "confirm_labels",
                "import_review",
                "local_recipes",
                "find_hf_skills",
                "find_datasets",
                "inspect_dataset",
                "benchmark",
                "fine_tune",
                "use_version",
                "guided_review",
                "list_decisions",
                "decide",
                "assess_saved",
                "add_examples",
                "fit_and_evaluate",
                "list_models",
                "run_saved",
            }
            for name, tool in exposed.items():
                assert "workspace" not in tool.input_schema["properties"]
                assert tool.annotations.read_only_hint == (
                    name
                    in (
                        "preview",
                        "list_models",
                        "find_hf_skills",
                        "local_recipes",
                        "list_decisions",
                        "find_datasets",
                        "inspect_dataset",
                    )
                )
                assert tool.annotations.open_world_hint == (
                    name in ("find_datasets", "inspect_dataset")
                )
            catalog = await call(client, "local_recipes")
            assert len(catalog["engines"]) == 2
            assert catalog["default_backend"] == "pretrained"
            blocked = await client.call_tool(
                "fit_and_evaluate",
                {"name": "new", "task": "Which category?", "source": "demo:history"},
            )
            assert blocked.is_error and "pretrained" in blocked.content[0].text
            assert not (await call(client, "list_models"))["models"]
            assert len((await call(client, "find_hf_skills"))["skills"]) == 18
            assert (await call(client, "preview"))["sources"] == ["mail.csv"]
            preview = await call(client, "preview", source="demo:history")
            assert preview["rows"] == 443
            trained = await call(
                client,
                "fit_and_evaluate",
                name="My cards",
                task="Sort card messages",
                source="demo:history",
                backend="builtin",
            )
            assert trained["status"] == "saved"
            await call(
                client,
                "add_examples",
                name="earlier",
                examples=[{"text": "first", "label": "CONFIDENTIAL"}],
            )
        async with connect(folder) as other:
            updated = await call(
                other, "add_examples", name="earlier", examples=[{"text": "second", "label": "B"}]
            )
            assert updated["labels"] == {"Category 1": 1, "Category 2": 1}
            models = await call(other, "list_models")
            assert models["models"][0]["version"] == trained["version"]
            result = await call(other, "run_saved", name="my-cards", source="mail.csv")
            assert result["rows"] == 3 and result["needs_review"] >= 1
            assert (folder / result["file"]).exists()
            assert (folder / "mail.csv").read_bytes() == original
            blocked = await other.call_tool("preview", {"source": "../CONFIDENTIAL.csv"})
            assert blocked.is_error
            assert "CONFIDENTIAL" not in blocked.model_dump_json()
            assert str(folder) not in blocked.model_dump_json()
            sheet = await call(other, "prepare_review", source="mail.csv", categories=["A", "B"])
            reviewed = await call(
                other,
                "confirm_labels",
                review_id=sheet["review_id"],
                decisions={"1": "A", "2": "B"},
            )
            assert reviewed["human_reviewed"] == 2
            lesson = await call(
                other,
                "add_examples",
                name="chat",
                examples=[{"text": "CONFIDENTIAL", "label": "A"}],
            )
            assert lesson["ready_to_try"] is False
            demo = await call(other, "try_knack")
            assert demo["training"]["status"] == "saved"
            assert demo["batch"]["rows"] == 12

            # A misidentified category column must not make local values visible in chat.
            private = "message,label\n" + "".join(
                f"{topic} item {i},CONFIDENTIAL {topic}\n"
                for topic in ("books", "clothes")
                for i in range(15)
            )
            (folder / "history.csv").write_text(private, encoding="utf-8")
            counts = await call(other, "preview", source="history.csv")
            assert counts["labels"] == {"Category 1": 15, "Category 2": 15}
            swapped = await call(
                other, "preview", source="history.csv", text_column="label", label_column="message"
            )
            assert "books item" not in json.dumps(swapped)
            local = await call(
                other,
                "fit_and_evaluate",
                name="shop",
                task="Sort products",
                source="history.csv",
                backend="builtin",
            )
            assert local["status"] == "saved"
            assert "CONFIDENTIAL" in (folder / local["report"]).read_text()
            reuse = await call(other, "run_saved", name="shop", source="history.csv")
            assert reuse["automatically_sorted"] == 30
            assert (folder / local["browser"]).is_file()
            (folder / "fresh.csv").write_text(
                "message,label\nCONFIDENTIAL books extra,CONFIDENTIAL books\nclothes,CONFIDENTIAL clothes\n"
            )
            evidence = await call(other, "assess_saved", name="shop", source="fresh.csv")
            assert evidence["tested"] == 2 and "mistakes" not in evidence["test"]
            sheet = await call(
                other,
                "prepare_review",
                source="mail.csv",
                categories=["A", "B"],
                review_scope=sheet["review_scope"],
            )
            path = folder / sheet["file"]
            path.write_text(
                path.read_text().replace(",," + sheet["review_id"], ",A," + sheet["review_id"])
            )
            receipt = await call(other, "import_review", review_id=sheet["review_id"])
            assert receipt["human_reviewed"] == 3
            for tool in ("guided_review", "decide"):
                reply = await other.call_tool(tool, {"name": "new", "source": "mail.csv"})
                assert reply.is_error and "CONFIDENTIAL" not in reply.model_dump_json()

    asyncio.run(exercise())


def test_demo_preserves_selected_default_across_restart_and_offline_policy(tmp_path):
    async def exercise():
        async with connect(tmp_path) as first:
            demo = await call(first, "try_knack")
            original = demo["training"]["version"]
            await call(first, "use_version", name="card-mail", version=original)
        async with connect(tmp_path, {"KNACK_MCP_OFFLINE": "1"}) as client:
            local = await call(client, "find_datasets", query="banking77")
            assert local["public_datasets"] and not local["online"]
            for tool, args in [
                ("find_datasets", {"query": "banking77", "online": True}),
                ("inspect_dataset", {"repo": "owner/repo", "revision": "a" * 40, "approved": True}),
            ]:
                result = await client.call_tool(tool, args)
                assert result.is_error and "lookups are disabled" in result.model_dump_json()
            trial = await call(client, "try_knack")
            assert trial["training"]["activation"] == "candidate"
            assert trial["batch"]["version"] == trial["training"]["version"] != original
            models = await call(client, "list_models")
            assert models["models"][0]["version"] == original
            batch = await call(client, "run_saved", name="card-mail", source="demo:inbox")
            assert batch["version"] == original

    asyncio.run(exercise())


def test_blank_sheet_replay_through_restarts(tmp_path):
    """Replay original public judgments, not predictions or a simulated accuracy study."""
    history = sample(HISTORY)
    source = tmp_path / "unlabeled history.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([["message"], *[[text] for text, _ in history]])
    original = source.read_bytes()
    fit = {
        "name": "replayed",
        "task": "Sort card questions",
        "source": source.name,
        "backend": "builtin",
    }

    async def exercise():
        seen = set()
        scope = None
        async with connect(tmp_path) as client:
            assert (await call(client, "fit_and_evaluate", **fit))["status"] == "more_labels_needed"
            control = await call(
                client, "fit_and_evaluate", **{**fit, "source": HISTORY, "name": "control"}
            )
        for _ in range((len(history) + 49) // 50):
            async with connect(tmp_path) as client:
                sheet = await call(
                    client,
                    "prepare_review",
                    source=source.name,
                    categories=["Delivery", "PIN", "Refund"],
                    count=50,
                    review_scope=scope,
                )
                scope = scope or sheet["review_scope"]
                assert sheet["review_scope"] == scope
                path = tmp_path / sheet["file"]
                with path.open(newline="", encoding="utf-8") as stream:
                    table = list(csv.reader(stream))
                for row in table[1:]:
                    i = int(row[0]) - 1
                    assert i not in seen and row[2:4] == ["", ""]
                    seen.add(i)
                    row[3] = history[i][1]
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows(table)
                receipt = await call(client, "import_review", review_id=sheet["review_id"])
                assert receipt["review_scope"] == scope
                assert receipt["human_reviewed"] == len(seen)
                assert "Refund" not in json.dumps(receipt)
        assert seen == set(range(443))
        async with connect(tmp_path) as client:
            assert (await call(client, "fit_and_evaluate", **fit))["status"] == "more_labels_needed"
            saved = await call(client, "fit_and_evaluate", **fit, review_scope=scope)
            assert saved["status"] == "saved"
            assert (tmp_path / saved["folder"] / "model.json").read_bytes() == (
                tmp_path / control["folder"] / "model.json"
            ).read_bytes()
        async with connect(tmp_path) as client:
            batch = await call(client, "run_saved", name=fit["name"], source="demo:inbox")
            assert batch["version"] == saved["version"] and batch["needs_review"] == 6
        assert source.read_bytes() == original

    asyncio.run(exercise())
