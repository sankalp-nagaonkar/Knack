import asyncio
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

from knack.files import Workspace
from knack.server import create_server

ROOT = Path(__file__).resolve().parents[1]


def package(folder):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/package_demo.py"), "--out", str(folder)],
        cwd=folder,
        check=True,
        timeout=20,
    )


def test_deterministic_bundle_matches_live_tools_and_excludes_user_content(tmp_path):
    package(tmp_path)
    first = {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    assert set(first) == {"Knack.mcpb", "Knack.pyz"}
    package(tmp_path)
    assert first == {file.name: file.read_bytes() for file in tmp_path.iterdir()}
    with ZipFile(tmp_path / "Knack.mcpb") as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert (
            manifest["version"]
            == tomllib.loads(bundle.read("pyproject.toml").decode())["project"]["version"]
        )
        assert manifest["user_config"]["workspace"]["required"]
        assert manifest["server"]["type"] == "uv"
        config = manifest["server"]["mcp_config"]
        assert "--frozen" in config["args"] and "--no-dev" in config["args"]
        tools = asyncio.run(create_server(Workspace(tmp_path)).list_tools())
        assert sorted(item["name"] for item in manifest["tools"]) == sorted(t.name for t in tools)
        for name in [
            manifest["server"]["entry_point"],
            manifest["icon"],
            "uv.lock",
            "src/knack/samples/source.json",
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
        ]:
            assert bundle.read(name)
        for name in bundle.namelist():
            assert not name.startswith(("/", "../"))
            assert not {".env", ".knack", ".venv", "Knack Results", "__pycache__"} & set(
                Path(name).parts
            )
            assert not name.endswith((".pyc", ".joblib", ".pkl", "model.json"))


def test_zipapp_needs_neither_installed_packages_nor_checkout(tmp_path):
    package(tmp_path)
    cmd = [sys.executable, "-I", "-S", str(tmp_path / "Knack.pyz"), "--json"]
    env = {"HOME": str(tmp_path), "PATH": os.defpath}
    trained = json.loads(
        subprocess.check_output(
            [*cmd, "demo"],
            cwd=tmp_path,
            env=env,
            timeout=20,
        )
    )
    batch = json.loads(
        subprocess.check_output(
            [*cmd, "--workspace", "Knack Demo", "run", "card-mail", "demo:inbox"],
            cwd=tmp_path,
            env=env,
            timeout=20,
        )
    )
    assert trained["training"]["version"] == batch["version"]
    assert trained["training"]["candidates"] == 2
    assert batch["rows"] == 12 and (tmp_path / "Knack Demo" / batch["file"]).exists()


@pytest.mark.parametrize("workspace", ["", "relative/path"])
def test_server_requires_explicit_absolute_workspace(tmp_path, workspace):
    process = subprocess.run(
        [sys.executable, "-I", "-m", "knack.server"],
        stdin=subprocess.DEVNULL,
        cwd=tmp_path,
        timeout=20,
        capture_output=True,
        env={"KNACK_WORKSPACE": workspace},
        text=True,
    )
    assert process.returncode != 0 and "KNACK_WORKSPACE" in process.stderr
    assert not process.stdout and not list(tmp_path.iterdir())
