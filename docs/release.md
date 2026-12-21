# Build and verify a demo release

The three archives are built from an allowlist, not a recursive copy of the checkout. The fourth demo file, `Try-Knack.html`, comes from running the new isolated zipapp on public data in a fresh directory. They are deterministic with unchanged inputs and build environment. Use a clean branch and uv 0.14.0, check the version in `pyproject.toml` and `desktop/manifest.json`, and run the [contributor checks](../CONTRIBUTING.md).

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
export UV_PYTHON_INSTALL_DIR="$scratch/python"
set -- tests/test_mcp.py tests/test_public_data.py::test_real_mcp_catalog_only_discloses_pinned_originals
.venv/bin/pytest -q "$@"
UV_OFFLINE=1 .venv/bin/pytest -q "$@"
unset KNACK_TEST_BUNDLE_ROOT UV_CACHE_DIR UV_PYTHON_INSTALL_DIR
```

Use a clean environment and a PATH containing uv but no suitable Python for a true Python-provisioning test. Invoke pytest by absolute path. Confirm the extension's new interpreter points into the temporary Python installation; merely clearing the package cache doesn't guarantee a cold Python start. These checks include preservation of the default, the offline lookup override, and masking private aliases in both MCP response channels. The replay uses the bundled public labels across nine sheets and compares model bytes. It isn't a human study.

On macOS with `sandbox-exec`, prefix a prepared test command with `sandbox-exec -p '(version 1)(allow default)(deny network*)'` for an OS-level network denial. Run the Mac ZIP after extraction, try a clear message and an unfamiliar one, then open the output CSV. Verify that input and output files are distinct. Check `python3.12 -I -S dist/Knack.pyz demo` separately. Run the [independent test audit](samples.md#one-more-check-outside-the-app) only after freezing the winner.

For optional Codex verification, run `.venv/bin/python scripts/check_codex.py --codex /absolute/path/to/codex`. The script starts two Codex app servers with temporary home and configuration directories and never starts a model turn. Codex itself may attempt network connections at startup. Use an OS network block to rule out those connections; a blocked preconnection can log an error without affecting local MCP. The experiment uses the Codex 0.179.0 protocol. It compares the tools against the manifest and verifies discovery of Knack skill metadata. Optionally add `--hf-mem /absolute/path/to/inspected/hf-mem/SKILL.md` after inspecting a pinned export. Only the Markdown is copied to the disposable home; the skill commands do not run.

## Browser check

Use a separate temporary Node install with a trusted local Google Chrome. These are QA dependencies, not shipped runtime dependencies. Only run this helper on your own freshly generated sample.

```sh
qa="$(mktemp -d)"
npm install --prefix "$qa" --ignore-scripts --no-audit --no-fund playwright-core@1.58.0 axe-core@4.11.4
NODE_PATH="$qa/node_modules" node scripts/check_browser.cjs dist/Try-Knack.html
```

It checks the offline browser context for unexpected page requests and errors, keyboard flow, review/edit/resume, narrow layout, CSV quoting and formula escaping, invalid files, reload and automated axe violations. This doesn't replace manual accessibility testing. Check that the installer, wheel and zipapp all generate the same public page. Rebuild twice with the same interpreter and compare all five files, including the wheel. Do not use an old `dist/` as input.

## Before opening a repository or distributing a build

- Check the complete reachable Git history, author addresses, PRs, comments, workflow logs and artifacts, not just the current files. Run a local secret scan with findings redacted. Review binary files, data provenance, licenses and the exact contents of each archive. Never upload private files to a scanner.
- Check dependency advisories for the locked public packages (for example, `uv audit --locked`, which uses an online advisory service). An empty scan isn't proof of safety. Distinguish disabled or unavailable checks from checks that passed.
- Verify the repository description and documentation match available features. Check Actions permissions, fork approvals, branch rules and private security reporting. Hosted tests are opt-in on private repositories; opening the repository enables them on subsequent pushes to main and pull requests. Never expose credentials to code from forks.

## Human checks and release boundary

- On a clean Mac, test the downloaded, unsigned launcher with normal OS protections. A local ZIP extraction is not a Gatekeeper test.
- In an authorized Claude Desktop profile, confirm custom extension installation, folder selection, first load, a public trial, restart and saved-model reuse. Check the summary against local output and uninstall. Do not edit someone's client settings to simulate this.
- Verify supported client claims and update [status](status.md). A passing stdio test is not a successful GUI installation. Check third-party terms and avoid exposing any private artifact.
- Calculate SHA-256 for the ZIP, MCPB, Python zipapp, HTML and wheel; verify the hashes after downloading the draft assets. Never upload working demo folders. Prepare a draft from the tested merge commit. Publishing, signing, changing visibility and listing in a third-party directory are separate decisions.
