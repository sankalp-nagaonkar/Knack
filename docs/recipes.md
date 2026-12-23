# Optional local models

The demo and explicit compact backends need none of this setup. New text fits [start with a pretrained baseline](pretrained.md). Pretrained adapters can train on CUDA, MPS or CPU. They do not activate a cloud account, request paid compute or use a chat subscription to label data.

| Mode | Needs past decisions? | Needs downloaded weights? | What persists |
| --- | --- | --- | --- |
| Pretrained text (default) | Yes | A matching local base | A task, base fingerprint and, only if needed, LoRA weights |
| Compact text | Yes | No | A standalone browser file, JSON weights and Python runner |
| Laya suggestions | No | A trusted general Laya base | A question and its choices, **not** new weights |
| Supervised Laya | Yes | No | A fixed-choice text checkpoint and recipe |
| SmolVLM images | Yes | A matching SmolVLM base | A LoRA adapter and recipe, **not** the base |

Use `knack recipes` to distinguish **models** (the starting point), **recipes** (what can be learned and the limits), and **versions** (your saved results, listed with `knack models`). This offline catalog is not an accuracy test. See the [runtime contract](contributing.md#adding-a-training-recipe).

## Setup for the person running Knack

Use a trusted checkout, Python 3.12 and [uv](https://docs.astral.sh/uv/). `uv run --locked knack recipes` lists the pinned sources and checks for optional modules and directory settings. A configured directory is not proof of a valid checkpoint. These examples assume a dedicated local folder called `work` and a separate private folder for bases. Do not use symlinks.

Choose only the extras you want. The libraries can be large **in addition to** any model download. From the checkout:

```sh
uv sync --locked --extra system1
# Or choose --extra vision. Include both flags together to keep both.
.venv/bin/knack recipes
```

For MCP, use that environment's absolute `.venv/bin/knack-mcp` executable and set `KNACK_WORKSPACE` to the absolute path of your dedicated folder. Set only approved base variables in the server environment. The small desktop extension doesn't install these extras; no MCP tool fetches weights. Running a later plain `uv sync` may remove extras. The zipapp isn't the optional training environment.

If you already have a trusted local base, point to it directly. Otherwise **review the size, terms and destination before authorizing a download**. Use only the command for the base you want, with a new directory under an existing physical parent. Never put credentials in these commands.

- [General English Laya](https://huggingface.co/convaiinnovations/laya/tree/ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5): 846,195,734 bytes, Apache-2.0. For `laya` text classification, suggestions and guided review.
- [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3): 517,886,820 bytes, Apache-2.0. For `smolvlm-text` classification and explicit `vision` image adapters.

```sh
.venv/bin/knack fetch laya /absolute/bases/laya --approve-download
.venv/bin/knack fetch smolvlm /absolute/bases/smolvlm --approve-download
```

The CLI requests fixed public files anonymously over HTTPS and checks [pinned file sizes and SHA-256 hashes](../src/knack/checkpoints.json). These are download sizes, not RAM estimates. For manually supplied bases Knack checks required files and detects later changes, not authenticity. Keep model folders private, stable and outside the workspace. Don't run unknown files. See [what's tested](status.md) before relying on the recipes.

## Suggest choices without training

With a local Laya base, ask: “Which messages are about a bill and which are about delivery? Make a suggestion for each. Don't train anything.” Or use:

```sh
export KNACK_LAYA_DIR=/absolute/bases/laya
.venv/bin/knack --workspace work decide routing mail.txt --task "What is this about?" \
  --choice Billing "A payment or bill" --choice Shipping "Delivery or tracking"
.venv/bin/knack --workspace work decide routing tomorrow.txt
.venv/bin/knack --workspace work guided-review routing mail.txt --count 12
```

Give 2–9 choices and short descriptions (up to 100 characters each), and a question up to 200 characters. Knack adds **Other** for unclear cases. Omit both question and choices to reuse the latest saved definition. New definitions get new versions. A named decision isn't a saved trained model.

`decide` handles up to 500 texts. Other, truncation, a score below 0.70 or a lead below 0.20 triggers review. Scores are not calibrated. To measure rather than guess, use `--evaluate` on a separate file with verified labels on every row, every named choice represented and no normalized duplicates. The check uses original file labels, never corrections from another decision. It cannot determine whether the base previously saw the examples.

`guided-review` samples up to twice the requested count, mixes random and uncertain messages and writes **two files**. Fill the blind [review sheet](review.md) before opening the suggestions. Only explicit human choices count. Keep its `review_scope` to continue the same task. Confirm before applying that scope to supervised training. A review sample selected for uncertainty is not a representative accuracy test.

## Train a fixed-choice text model

Use the `system1` extra, **without** a general checkpoint. Provide 2–6 labels, at least ten distinct messages per category and at most 2,000 rows per batch. Prefer many more examples than the minimum.

```sh
.venv/bin/knack --workspace work train routing history.csv --backend system1 --task "Route mail"
.venv/bin/knack --workspace work run routing tomorrow.txt
.venv/bin/knack --workspace work assess routing newly-checked.csv
```

The [Laya engine](laya-engine.md) learns a vocabulary from the training partition only, fits a small encoder from scratch and reloads it before evaluation. Changing the set of answers needs new training. Keep the five checkpoint files and `recipe.json` together; use the same runtime and workspace for Knack's versioned commands. This is not a general model for arbitrary questions.

## Fine-tune an image sorter

Use the `vision` extra. Approve both the local table **and the referenced pictures**. Example layout, not enough data to train:

```csv
image,label
parts/one.png,nut
parts/two.jpg,bolt
```

Use verified labels in the original table. Text review sheets cannot verify what is in a picture. Do not replace images under already-labeled paths. Paths are relative to the workspace, not the table's parent. Include at least ten distinct images for each of 2–8 categories. Use a short, single-line question. As elsewhere in the app, use plain category names up to 64 characters.

```sh
export KNACK_SMOLVLM_DIR=/absolute/bases/smolvlm
.venv/bin/knack --workspace work train parts history.csv --backend vision \
  --text-column image --task "Which part is shown?" --epochs 1
.venv/bin/knack --workspace work run parts next.csv --text-column image --version VERSION
.venv/bin/knack --workspace work assess parts checked.csv --text-column image --version VERSION
```

Limit each batch to 100 rows and 64 MiB of image files in total. Use still PNG or JPEG, at most 16 MiB, 16 million pixels and 8192 pixels per edge per file. Training and assessment skip unlabeled rows without opening those images. Inference reads every referenced image. Knack compares dimensions and oriented RGB pixels before splitting. Renames and lossless copies don't create another example. Similar scenes, crops and lossy copies can evade this check.

[SmolVLM LoRA](vision-engine.md) updates a small set of weights for 1–10 epochs. Knack scores the original frozen base and saved adapter on the same examples. A passing adapter is an **inactive candidate**. Replace VERSION with its ID. **Keep the exact base** alongside your installation. The adapter alone cannot make predictions. A score below 0.70 asks for review, but unrelated images can still receive a confident answer. There is no captioning or image generation.

## Update without replacing a working model

Use `knack --workspace work fine-tune routing extra.csv --version PARENT` to adapt a saved pretrained text version (one pass by default) or continue a supervised scratch Laya checkpoint (four passes by default). For an existing image adapter, add `--text-column image` (one pass by default). Both accept 1–10 passes. Only use new verified labels for the same task. If you have too few for a split, add `--check-source check.csv` with at least ten distinct, fresh examples per category. The combined rows and images must fit the recipe limits. Don't use the reserved independent test split here. If both files contain the same input with different answers, correct the disagreement first. Matching copies are excluded from the check.

Knack reloads the parent, updates its weights with a fresh optimizer and compares both versions on the same validation examples. Only if those pass does it check the holdout. A lower macro F1, fewer correct examples in any class, more automatic errors, or fewer correct automatic decisions block the update. An unsuccessful gate leaves a report but no new version. A pass isn't a deployment or proof of generalization. [Benchmark](benchmark.md) both on new data. Use `run NAME FILE --version VERSION` for a one-time trial or `use-version NAME VERSION` to switch or roll back the default. No earlier weights are edited.

Selection checks the saved files and loads optional checkpoints with the installed runtime before changing the default. If a chosen version disappears, unpinned runs stop. Use `models NAME` to see the surviving versions and choose one explicitly; there is no automatic rollback.

Both supervised recipes use [the same validation and holdout gates](learning.md#what-the-evidence-means) as text. Neither exports a browser model. Training on CPU may take longer than an assistant's tool timeout; check `models` before retrying.
