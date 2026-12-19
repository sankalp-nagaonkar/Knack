# Set up Knack

The demo runs on a Mac. Start with an empty, dedicated folder you control. Avoid your home folder, a folder synchronized to the cloud or an alias to another folder. Nothing requires a Knack account, an API key or a GPU.

## Mac demo

1. Download `Knack-Mac-demo.zip` from [Releases](https://github.com/sankalp-nagaonkar/Knack/releases) and unzip it in a writable local folder. Use only files you trust.
2. Open **Try Knack.command** beside `Knack.pyz`. It opens Terminal, trains on the sample and lets you type new messages. Try *I need a refund* and *xyzzy*. A blank line finishes.
3. Find your files in **Knack Demo → Knack Results** beside the launcher. It never installs software. A compatible Python 3.12 or 3.13 must already be installed. If macOS blocks the unsigned download, do not disable system protections. Build from trusted source instead.

## Claude Desktop on Mac

This is an **experimental unsigned extension**, not a listing in the Claude directory. It requires a Desktop version with the MCPB 0.4 **uv** runtime. [Anthropic's instructions](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop) describe custom installation. Work or school settings may prohibit it.

1. Open **Settings → Desktop app → Extensions → Manage** (older layout: **Settings → Extensions**).
2. Under **Advanced settings → Extension Developer**, choose **Install Extension…** and select `Knack.mcpb`.
3. Review the permissions and choose an empty **Knack folder**. Enabling Knack permits reading supported files in that folder and its subfolders and writing results there. On first setup uv may fetch Python and packages, not model weights.
4. Start a chat. Ask **“Use Knack's public sample. What did it learn and what should I review?”** Approve the tool only if the action matches.

If tools don't appear, check the folder, restart Desktop and check the extension logs for runtime support. The packaged launch command, clean dependency provisioning, stdio and restart are tested. **Installation through Claude's actual UI has not been verified.** Use the offline demo if your version lacks uv support.

## Codex

For a checkout with uv, create a dedicated folder, then register the local server once. This command deliberately changes your Codex MCP configuration. Replace the example folder with the absolute path of your own non-symlinked folder. Run from the repo:

```sh
codex mcp add knack --env "KNACK_WORKSPACE=/absolute/path/to/your/folder" -- \
  "$(command -v uv)" run --directory "$(pwd -P)" --frozen --no-dev knack-mcp
codex mcp list
```

Restart the client and try [the conversation](demo.md). To disconnect: `codex mcp remove knack`. This leaves local models intact. You can optionally install [the Knack skill](../skills/knack/SKILL.md) in a client that supports skills. It teaches the conversation; it does not run the tools by itself.

The Codex app-server's MCP client was tested without a model turn. [OpenAI documents](https://developers.openai.com/codex/mcp/) shared MCP settings for supported ChatGPT desktop, Codex CLI and IDE clients on the same host. This does not verify any particular ChatGPT client, remote agent or browser-only chat. Do not expose your workspace as a public HTTP service.

## Terminal

With Python 3.12 or 3.13 on a supported POSIX system, the standalone release needs no installed libraries:

```sh
python3.12 -I -S Knack.pyz demo --interactive
python3.12 -I -S Knack.pyz --workspace "Knack Demo" models
python3.12 -I -S Knack.pyz --workspace "Knack Demo" run card-mail demo:inbox
```

The zipapp omits the MCP server. With a checkout and uv, replace `python3.12 -I -S Knack.pyz` with `uv run --locked knack`. For example:

```sh
mkdir -p workspace
uv run --locked knack --workspace workspace preview
uv run --locked knack --workspace workspace train support demo:history --task "Sort card requests"
uv run --locked knack --workspace workspace run support demo:inbox
```

Use `--json` before the command for machine-readable output. Exit status 1 means no model passed or more labels are needed; 2 indicates a user input error. To compare a third candidate from TuiML, use `uv run --locked --extra tuiml knack demo`. The extra installs a much larger set of libraries. It is optional, never installed by the default demo, and not needed to reuse its exports.

## Build from source

From a trusted clone with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
uv run --locked python scripts/package_demo.py
uv build --wheel
```

Find the launcher archive, Python zipapp, extension and wheel in `dist/`. The first three are built with the standard library; the extension bundles source, pinned project metadata and the public sample, not an interpreter, installed dependencies, credentials or private workspaces. See [release checks](release.md).

## Remove Knack

Disable or remove the extension in the same client settings, or remove the Codex registration above. Keep any model folders you want. To discard local results and collected decisions, delete **Knack Results** and **.knack** in the chosen folder yourself. The latter is hidden; in Finder use Command + Shift + period to show hidden files. Removing the extension alone does not delete your work.
