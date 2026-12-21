# Contributing to Knack

Start with [what the product is for](docs/mission.md) and the [interface contracts](docs/contributing.md). The most useful change is one that helps a person get a reliable decision on a new batch, not just a better-looking score. Please open an issue to discuss a new runtime, data source or provider before adding it.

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

The minimal run skips optional TuiML, Parquet, System 1 and vision tests. Use Node on PATH for the JavaScript parity tests. Check the optional CPU workflows in a **separate environment** when changing training or model I/O. Only provision it after approving the much larger library install:

```sh
UV_PROJECT_ENVIRONMENT=.venv-all uv sync --locked --all-extras
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false .venv-all/bin/python -m pytest -q
```

The optional tests generate tiny local checkpoints. No public weight download, cloud account, provider call or user configuration change is required. Do not infer pretrained quality from them. Release checks include real stdio sessions, standalone prediction, Chrome and the [packaged demo](docs/release.md).

## Pull requests

- Include the user-visible outcome, privacy impact, test commands and anything not verified. Use small commits. Run the checks against the integrated tree before merging.
- Use temporary directories and public or clearly synthetic test fixtures. Never submit a private dataset, customer message, token, model export or transcript. Do not use synthetic examples as evidence of real model performance.
- Keep agent-facing instructions in sync with visible tool behavior. When changing metrics, explain the split, label origin and release gate. Keep the portable runner compatible with existing exports.
- Contributions to the source are under the repository's MIT license. Document the origin, terms and transformations of any third-party work. See [security reporting](SECURITY.md) before opening a public issue about a vulnerability.
