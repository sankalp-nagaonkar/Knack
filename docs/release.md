# Build and verify a demo release

The three demo archives are generated from an allowlist, not a recursive copy of the checkout. They are deterministic with unchanged inputs and build environment. Use a clean branch, check the version in `pyproject.toml` and `desktop/manifest.json`, and run the [contributor checks](../CONTRIBUTING.md).

```sh
uv sync --locked --extra tuiml
.venv/bin/python scripts/package_demo.py
uv build --wheel
npx --yes @anthropic-ai/mcpb@2.1.2 validate desktop/manifest.json
npx --yes @anthropic-ai/mcpb@2.1.2 info dist/Knack.mcpb
```

## Test the artifact, not just the source

Unpack **only the build you just produced**. The following test executes its configured command with a throwaway directory and a real MCP SDK client. uv may download Python and dependencies. The second run uses the same install offline.

```sh
scratch="$(mktemp -d)"
scratch="$(cd "$scratch" && pwd -P)"
.venv/bin/python -m zipfile -e dist/Knack.mcpb "$scratch/Knack extension"
export KNACK_TEST_BUNDLE_ROOT="$scratch/Knack extension"
export UV_CACHE_DIR="$scratch/cache"
.venv/bin/pytest -q tests/test_mcp.py
UV_OFFLINE=1 .venv/bin/pytest -q tests/test_mcp.py
unset KNACK_TEST_BUNDLE_ROOT UV_CACHE_DIR
```

On macOS with `sandbox-exec`, prefix a prepared test command with `sandbox-exec -p '(version 1)(allow default)(deny network*)'` for an OS-level network denial. Run the Mac ZIP after extraction, try a clear message and an unfamiliar one, then open the output CSV. Verify that input and output files are distinct. Check `python3.12 -I -S dist/Knack.pyz demo` separately. Run the [independent test audit](samples.md#one-more-check-outside-the-app) only after freezing the winner.

For optional Codex verification, run `.venv/bin/python scripts/check_codex.py --codex /absolute/path/to/codex`. The script starts two Codex app servers with temporary home and configuration directories and never starts a model turn. Codex itself may attempt network connections at startup. Use an OS network block to rule out those connections; a blocked preconnection can log an error without affecting local MCP. The experiment uses the Codex 0.179.0 protocol.

## Human checks and release boundary

- On a clean Mac, test the downloaded, unsigned launcher with normal OS protections. A local ZIP extraction is not a Gatekeeper test.
- In an authorized Claude Desktop profile, confirm custom extension installation, folder selection, first load, a public trial, restart and saved-model reuse. Check the summary against local output and uninstall. Do not edit someone's client settings to simulate this.
- Verify supported client claims and update [status](status.md). A passing stdio test is not a successful GUI installation. Check third-party terms and avoid exposing any private artifact.
- Calculate SHA-256 for the ZIP, MCPB, Python zipapp and wheel; verify the hashes after downloading the draft assets. Never upload working demo folders. Prepare a draft from the tested merge commit. Publishing, signing, changing visibility and listing in a third-party directory are separate decisions.
