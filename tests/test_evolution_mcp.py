"""Real stdio clients: anonymous discovery, candidate staging, common tests, activation and undo."""

import asyncio
import json
from importlib.util import find_spec

import pytest
from test_mcp import call, connect


def test_offline_discovery_denials_and_rollback(tmp_path):
    async def run():
        async with connect(tmp_path, {"HF_TOKEN": "CONFIDENTIAL"}) as client:
            offline = await call(client, "find_datasets", query="card refunds")
            assert not offline["online"] and offline["bundled"][0]["rows"] == 443
            assert not (await call(client, "list_decisions"))["decisions"]
            denied = await client.call_tool(
                "inspect_dataset", {"repo": "example/folder", "revision": "a" * 40}
            )
            assert denied.is_error and "Approve" in denied.model_dump_json()
            for name, args in [
                ("find_datasets", {"query": "banking77", "online": "true"}),
                (
                    "inspect_dataset",
                    {"repo": "PolyAI/banking77", "revision": "a" * 40, "approved": 1},
                ),
            ]:
                invalid = await client.call_tool(name, args)
                assert invalid.is_error and "bool" in invalid.model_dump_json().lower()
            args = {
                "name": "messages",
                "source": "demo:history",
                "task": "Sort requests",
                "backend": "builtin",
            }
            first = await call(client, "fit_and_evaluate", **args)
            second = await call(client, "fit_and_evaluate", **args)
            assert first["version"] != second["version"]
            await call(client, "use_version", name="messages", version=first["version"])
        async with connect(tmp_path) as client:
            queue = await call(client, "run_saved", name="messages", source="demo:inbox")
            assert queue["version"] == first["version"]
            (tmp_path / "independent.csv").write_text(
                "text,label\nCONFIDENTIAL card delivery,Delivery\nreset PIN,PIN\nclaim refund,Refund\n"
            )
            result = await call(
                client,
                "benchmark",
                source="independent.csv",
                models=["messages", "messages@" + second["version"]],
            )
            assert result["tested"] == 3 and "Refund" not in json.dumps(result)
            bad = await client.call_tool(
                "fine_tune",
                {"name": "messages", "version": first["version"], "source": "independent.csv"},
            )
            assert bad.is_error and "supervised System 1" in bad.model_dump_json()

    asyncio.run(run())


@pytest.mark.skipif(find_spec("laya") is None, reason="optional System 1 runtime")
def test_real_mcp_candidate_pin_restart_promote_and_undo(tmp_path):
    for part in ("history", "updates", "checks"):
        rows = [
            {"text": f"{words} {part} {i}", "label": f"CONFIDENTIAL {j}"}
            for i in range(20)
            for j, words in enumerate(("apple tree fruit", "drill hammer tool"))
        ]
        (tmp_path / f"{part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    async def run():
        async with connect(tmp_path) as client:
            parent = await call(
                client,
                "fit_and_evaluate",
                name="pilot",
                task="Separate two types",
                source="history.jsonl",
                backend="system1",
            )
            version = parent["version"]
        async with connect(tmp_path) as client:
            update = await call(
                client, "fine_tune", name="pilot", version=version, source="updates.jsonl", epochs=1
            )
            assert update["activation"] == "candidate" and update["parent_version"] == version
            assert update["comparison"]["holdout"]["after"]["macro_f1"] == 1
        async with connect(tmp_path) as client:
            assert (await call(client, "list_models"))["models"][0]["version"] == version
            result = await call(
                client,
                "benchmark",
                source="checks.jsonl",
                models=["pilot", "pilot@" + update["version"]],
            )
            assert result["tested"] == 40 and all(
                row["auto_errors"] == 0 for row in result["models"]
            )
            await call(client, "use_version", name="pilot", version=update["version"])
        async with connect(tmp_path) as client:
            assert (await call(client, "run_saved", name="pilot", source="checks.jsonl"))[
                "version"
            ] == update["version"]
            await call(client, "use_version", name="pilot", version=version)
        async with connect(tmp_path) as client:
            assert (await call(client, "list_models"))["models"][0]["version"] == version

    asyncio.run(run())
