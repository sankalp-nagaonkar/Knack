"""Exercise Codex's own MCP client with no model turn and a disposable CODEX_HOME.

Run with a trusted codex executable (tested with 0.179.0). Does not change the user's
client configuration, use their credentials, or run a prompt.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def session(codex: str, workspace: Path, env: dict[str, str], train: bool) -> dict:
    with subprocess.Popen(
        [codex, "--no-daemon", "app-server"],
        cwd=workspace,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:

        def request(method: str, params: dict, seq: int | None = None):
            message = {"method": method, "params": params, "jsonrpc": "2.0"}
            if seq is not None:
                message["id"] = seq
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()
            if seq is None:
                return
            for line in server.stdout:
                reply = json.loads(line)
                if "method" not in reply and reply.get("id") == seq:
                    if "error" in reply:
                        raise RuntimeError(reply["error"])
                    return reply["result"]
            raise RuntimeError("Codex ended before replying.")

        try:
            request(
                "initialize",
                {
                    "clientInfo": {"name": "knack_check", "version": "0.1"},
                    "capabilities": {"experimentalApi": True, "requestAttestation": False},
                },
                1,
            )
            request("initialized", {})
            session = request("thread/start", {"cwd": str(workspace), "ephemeral": True}, 2)
            thread = session["thread"]["id"]
            status = request("mcpServerStatus/list", {"threadId": thread, "serverName": "knack"}, 3)
            tools = status["data"][0]["tools"]
            print("Codex discovered:", ", ".join(sorted(tools)))
            tool = "try_knack" if train else "run_saved"
            params = {} if train else {"name": "card-mail", "source": "demo:inbox"}
            result = request(
                "mcpServer/tool/call",
                {
                    "threadId": thread,
                    "server": "knack",
                    "tool": tool,
                    "arguments": params,
                },
                4,
            )
            if result.get("isError"):
                raise RuntimeError(result["content"])
            return result["structuredContent"]
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex", help="executable on PATH or full path")
    codex = parser.parse_args().codex
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        workspace = root / "sample"
        workspace.mkdir()
        (root / "codex").mkdir()
        env = {
            "HOME": str(root),
            "CODEX_HOME": str(root / "codex"),
            "PATH": os.environ["PATH"],
            "TMPDIR": str(root),
            "CODEX_DISABLE_UPDATE_NOTIFIER": "1",
        }
        subprocess.run(
            [
                codex,
                "--no-daemon",
                "mcp",
                "add",
                "knack",
                "--env",
                f"KNACK_WORKSPACE={workspace}",
                "--",
                sys.executable,
                "-I",
                "-m",
                "knack.server",
            ],
            cwd=workspace,
            env=env,
            timeout=20,
            check=True,
        )
        first = session(codex, workspace, env, True)
        second = session(codex, workspace, env, False)
        if (
            first["training"]["version"] != second["version"]
            or second["rows"] != 12
            or first["batch"]["file"] == second["file"]
            or not (workspace / second["file"]).is_file()
        ):
            raise RuntimeError("Batch reuse check failed.")
        print("Verified: two Codex processes, one model, two different 12-row output files.")


if __name__ == "__main__":
    main()
