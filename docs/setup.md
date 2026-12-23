# Set up Knack

The demo runs on a Mac. Start with an empty, dedicated folder you control. Avoid your home folder, a folder synchronized to the cloud or an alias to another folder. Nothing requires a Knack account, an API key or a GPU.

**Before connecting an assistant:** file names, summaries and original public categories selected for a recognized import can reach the chat provider. Review the exact words or dataset ID and revision before approving an online Hugging Face lookup. The assistant can supply the approval flag; Knack does not prompt again. To block those lookups in a server you configure, set `KNACK_MCP_OFFLINE=1` in its environment at startup. This doesn't restrict other client tools or installation traffic. [What leaves your computer](../SECURITY.md)

## Browser sample

Open **Try-Knack.html** from a trusted [build](#build-from-source). This is the simplest option: the public card sorter runs inside your browser without downloading dependencies or sending messages. It doesn't train. See [the walkthrough](demo.md). If a published asset isn't available, build from a trusted checkout. No signed installer is provided.

## Mac demo

1. Get `Knack-Mac-demo.zip` from the same build and unzip it in a writable local folder. Use only files you trust.
2. Open **Try-Knack.html** for the already-trained example, or **Try Knack.command** beside `Knack.pyz` to train it yourself. The command opens Terminal, trains on the sample and lets you type new messages. Try *I need a refund* and *xyzzy*. A blank line finishes.
3. After training, find your files in **Knack Demo → Knack Results** beside the launcher. It never installs software. Training requires an existing Python 3.12 or 3.13; the included HTML file does not. If macOS blocks the unsigned download, do not disable system protections. Build from trusted source instead.

## Claude Desktop on Mac

This is an **experimental unsigned extension**, not a listing in the Claude directory. It requires a Desktop version with the MCPB 0.4 **uv** runtime. [Anthropic's instructions](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop) describe custom installation. Work or school settings may prohibit it.

1. Open **Settings → Desktop app → Extensions → Manage** (older layout: **Settings → Extensions**).
2. Under **Advanced settings → Extension Developer**, choose **Install Extension…** and select `Knack.mcpb`.
3. Review the permissions and choose an empty **Knack folder**. Enabling Knack permits reading supported files in that folder and its subfolders and writing results there. On first setup uv may fetch Python and packages, not model weights.
4. Start a chat. Ask **“Use Knack's public sample. What did it learn and what should I review?”** Approve the tool only if the action matches.

If tools don't appear, check the folder, restart Desktop and check the extension logs for runtime support. In clean 0.3 tests the packaged command provisioned Python 3.12.16 and the locked packages with uv 0.14.0 and restarted offline. In an earlier test with uv 0.8.16, a cold Python download timed out; a preinstalled 3.12 worked. If your client can't provision Python, use the browser sample or a trusted local install rather than disabling security controls. **Installation through Claude's actual UI has not been verified.** Use the offline demo if your version lacks uv support.

## Codex

For a checkout with uv, create a dedicated folder, then register the local server once. This command deliberately changes your Codex MCP configuration. Replace the example folder with the absolute path of your own non-symlinked folder. Run from the repo:

```sh
codex mcp add knack --env "KNACK_WORKSPACE=/absolute/path/to/your/folder" -- \
  "$(command -v uv)" run --directory "$(pwd -P)" --frozen --no-dev knack-mcp
codex mcp list
```

Restart the client and try [the conversation](demo.md). To disconnect: `codex mcp remove knack`. This leaves local models intact. You can optionally install [the Knack skill](../skills/knack/SKILL.md) in a client that supports skills. It teaches the conversation; it does not run the tools by itself.

The Codex app-server's MCP client was tested without a model turn. [OpenAI documents](https://developers.openai.com/codex/mcp/) shared MCP settings for supported ChatGPT desktop, Codex CLI and IDE clients on the same host. This does not verify any particular ChatGPT client, remote agent or browser-only chat. Do not expose your workspace as a public HTTP service.

## Other local clients

Use a client that supports local stdio MCP. With a locked installation, point it at the absolute path of `.venv/bin/knack-mcp`, set `KNACK_WORKSPACE` to the dedicated absolute folder and optionally provide [the skill](../skills/knack/SKILL.md). The skill is instructions, not the engine. Review project-level configuration before trusting it. Don't grant a general-purpose agent access to your data just to run this demo.

Separate Pi sessions exercised the public sample and reuse through MCP with the skill. [Verified scope](status.md) distinguishes these from a human trial. For System 1 or images, see [optional local installation](recipes.md). Merely finding a tool doesn't mean the optional dependencies or base are installed.

## Terminal

With Python 3.12 or 3.13 on a supported POSIX system, the standalone release needs no installed libraries:

```sh
python3.12 -I -S Knack.pyz demo --interactive
python3.12 -I -S Knack.pyz --workspace "Knack Demo" models
python3.12 -I -S Knack.pyz --workspace "Knack Demo" run card-mail demo:inbox
```

The zipapp omits the MCP server and does not install optional engines. `--workspace` goes **before** the command. Use `--workspace .` inside the dedicated folder, or set `KNACK_WORKSPACE`. Input names and returned paths are relative to that folder. With a checkout and uv, replace `python3.12 -I -S Knack.pyz` with `uv run --locked knack`. For example:

```sh
mkdir -p workspace
uv run --locked knack --workspace workspace preview
uv run --locked knack --workspace workspace train support demo:history --backend builtin --task "Sort card requests"
uv run --locked knack --workspace workspace run support demo:inbox
```

This example requests a compact export explicitly. For a new text decision, [choose a pretrained model](pretrained.md) and use its configured environment. For your own data, try `uv run --locked knack --workspace workspace preview history.csv`. Use [a message and label column](files.md), or [make a private sheet](review.md) before training.

Use `--json` before the command for machine-readable output. Exit status 1 means more labels are needed, a quality goal failed, an experiment stopped or a requested external check failed or was unavailable. An inactive candidate can still exist. Status 2 indicates an input, setup or processing error. To compare a third candidate from TuiML, use `uv run --locked --extra tuiml knack demo`. The extra installs a much larger set of libraries. It is optional, never installed by the default demo, and not needed to reuse its exports.

## No local examples?

Ask for an offline dataset suggestion first. The [dataset guide](datasets.md) explains how to verify labels, approve a specific subset and check it separately. For Parquet sources install the optional reader with `uv sync --locked --extra parquet` and use `.venv/bin/knack`. A plain sync or run may remove extras. The launcher, zipapp and default desktop extension do not install the reader. No assistant tool downloads the files. Use your own terminal for any opt-in authentication; [check token precedence](../SECURITY.md#hugging-face-datasets) first.

## Build from source

From a trusted clone with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
uv run --locked python scripts/package_demo.py
uv build --wheel
```

Find the launcher archive, Python zipapp, extension, browser sample and wheel in `dist/`. The first four are built with the standard library; the extension bundles source, pinned project metadata and the public sample, not an interpreter, installed dependencies, credentials or private workspaces. See [release checks](release.md).

## Remove Knack

Disable or remove the extension in the same client settings, or remove the Codex registration above. Back up the entire private workspace if you want versioned reuse and assessment, including hidden metadata. A compact Sort.html works by itself. Every pretrained version needs its matching base. Manually exported skills and downloaded bases live in the separate destinations you chose. To discard local results and collected decisions, delete **Knack Results** and **.knack** in the chosen folder yourself. The latter is hidden; in Finder use Command + Shift + period to show hidden files. Removing the extension alone does not delete your work.
