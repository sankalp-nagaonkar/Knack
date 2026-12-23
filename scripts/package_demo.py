"""Build deterministic local release artifacts from an explicit list, not the user's folder."""

import argparse
import json
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "knack"
ENGINE = (
    "__init__.py",
    "__main__.py",
    "cli.py",
    "advanced.py",
    "recipes.py",
    "assessment.py",
    "benchmark.py",
    "tuning.py",
    "experiments.py",
    "hf_datasets.py",
    "datasets.py",
    "public_data.py",
    "public_datasets.json",
    "_parquet.py",
    "hf_models.py",
    "checkpoints.json",
    "hf_skills.py",
    "laya_engine.py",
    "laya_lora.py",
    "_laya.py",
    "system_one.py",
    "vision_engine.py",
    "portable.py",
    "web/predict.js",
    "web/sort.js",
    "web/sort.css",
    "web/sort.html",
    "errors.py",
    "files.py",
    "learning.py",
    "predict.py",
    "sources.py",
    "workflow.py",
    "samples/history.csv",
    "samples/inbox.csv",
    "samples/source.json",
)


def archive(output: Path, contents: dict[str, bytes]) -> None:
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        for name, data in sorted(contents.items()):
            entry = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".command") else 0o100644) << 16
            bundle.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def build(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    manifest = (ROOT / "desktop/manifest.json").read_bytes()
    if json.loads(manifest)["version"] != version:
        raise ValueError("Match the desktop version to pyproject.toml.")
    notices = {name: (ROOT / name).read_bytes() for name in ("LICENSE", "THIRD_PARTY_NOTICES.md")}
    core = {f"knack/{name}": (PACKAGE / name).read_bytes() for name in ENGINE}
    desktop = {f"src/{name}": value for name, value in core.items()}
    archive(
        output / "Knack.mcpb",
        {
            **notices,
            **desktop,
            **{
                name: (ROOT / name).read_bytes()
                for name in ("pyproject.toml", "uv.lock", ".python-version", "README.md")
            },
            "src/knack/server.py": (PACKAGE / "server.py").read_bytes(),
            "src/server.py": (ROOT / "desktop/server.py").read_bytes(),
            "icon.png": (ROOT / "desktop/icon.png").read_bytes(),
            "manifest.json": manifest,
        },
    )
    archive(
        output / "Knack.pyz",
        {
            **notices,
            **core,
            "__main__.py": b"from knack.cli import main\nraise SystemExit(main())\n",
        },
    )
    # The ready-to-use HTML is built by the exact zipapp we ship. No external
    # workspace, user inputs, optional dependencies or non-deterministic paths.
    with tempfile.TemporaryDirectory() as scratch:
        workspace = Path(scratch).resolve()
        result = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str((output / "Knack.pyz").absolute()),
                    "--workspace",
                    str(workspace),
                    "--json",
                    "demo",
                    "--backend",
                    "builtin",
                ],
                cwd=workspace,
                timeout=30,
            )
        )
        browser = workspace / result["training"]["browser"]
        (output / "Try-Knack.html").write_bytes(browser.read_bytes())
    archive(
        output / "Knack-Mac-demo.zip",
        {
            "Knack/Try Knack.command": (ROOT / "desktop/Try Knack.command").read_bytes(),
            "Knack/Knack.pyz": (output / "Knack.pyz").read_bytes(),
            "Knack/Try-Knack.html": (output / "Try-Knack.html").read_bytes(),
            **{f"Knack/{name}": data for name, data in notices.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    build(parser.parse_args().out)
