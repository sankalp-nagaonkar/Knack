# Contributing to Knack

Start with [what the product is for](docs/mission.md) and the [interface contracts](docs/contributing.md). The most useful change is one that helps a person get a reliable decision on a new batch, not just a better-looking score. Please open a discussion before adding a new runtime, data source or provider.

## Local checks

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Work in a topic branch from current main.

```sh
uv sync --locked
.venv/bin/ruff format --check .
.venv/bin/ruff check .
.venv/bin/pytest -q
uv sync --locked --extra tuiml
.venv/bin/pytest -q
```

The first run should skip only optional TuiML tests. The extra installs larger numerical libraries. Release checks include a real MCP session, standalone model prediction and the [packaged demo](docs/release.md). No cloud account, API calls or client configuration changes are required for the suite.

## Pull requests

- Include the user-visible outcome, privacy impact, test commands and anything not verified. Use small commits. Run the checks against the integrated tree before merging.
- Use temporary directories and public or clearly synthetic test fixtures. Never submit a private dataset, customer message, token, model export or transcript. Do not use synthetic examples as evidence of real model performance.
- Keep agent-facing instructions in sync with visible tool behavior. When changing metrics, explain the split, label origin and release gate. Keep the portable runner compatible with existing exports.
- Contributions to the source are under the repository's MIT license. Document the origin, terms and transformations of any third-party work. See [security reporting](SECURITY.md) before opening a public issue about a vulnerability.
