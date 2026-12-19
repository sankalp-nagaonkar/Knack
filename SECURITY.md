# Privacy and security

Knack is local software, not a security boundary around the assistant. Use a dedicated folder with copies of data you have permission to process. Don't use home, system, shared or cloud-synced folders. The local runtime needs no API keys. It does not open a network listener, record a screen, request paid compute or upload data. Initial runtime and package installation can use the network. Two separate, opt-in CLI commands can also download public assets; neither is an MCP tool.

## What can leave your computer?

The assistant receives tool arguments and replies. Those can include file and model names, relative paths, counts, quality metrics, review row numbers and choices, and anything you type in chat. Even metadata can be sensitive. **Don't paste private examples into a cloud chat.** Tool descriptions are guidance, not access controls. Other tools in your assistant may have their own file or network permissions.

- Knack's MCP server takes its root only at startup. It doesn't expose a file reader. It numbers private file categories in summaries rather than returning their strings, even if a column was mapped incorrectly. The public demo and choices supplied in chat can include names.
- The CSV and full report stay local. Model vocabulary may contain identifying words, even without the source messages. Treat all generated files as sensitive, including the standalone HTML. `.knack` includes local lessons, correction history, saved decision definitions, version receipts and hashes of fitting inputs. Hashes can reveal whether a guessed input occurred. These are not encrypted by Knack. See [removal instructions](docs/setup.md#remove-knack).
- Use a workspace only you control. Knack refuses linked files and directory traversal, checks model content against its local receipt and never deserializes pickle. A digest detects accidents; it doesn't authenticate files against someone who can change the entire folder. Don't import or execute an unknown model folder. CSV output prefixes possible spreadsheet formulas with an apostrophe. Keep spreadsheet protections enabled.
- A classifier can be confidently wrong, especially for unfamiliar topics or shifts in data. It has no authorization to send, delete, refund or act. Check decisions before taking action. Don't use this demo for consequential decisions about people.

## Local files, reviews and optional integrations

- Use only data and models you may process. Knack does not verify a label's truth or license. Never treat a suggested category, blank cell or assistant guess as a human decision. `import_review` checks the entire sheet, not the identity of the editor. Don't edit, import or train concurrently. Review scopes prevent accidental mixing, not intentional reuse. Old unscoped logs aren't applied.
- With vision, approve the manifest **and** each referenced image. Only use verified labels in the manifest. Never change images in place under previously labeled paths. The deduplication check compares decoded pixels, not visual similarity or the correctness of a label.
- Open only trusted browser exports. The HTML has no remote dependencies; it is still code. Browser extensions, OS clipboard or spelling services, external credit links and files saved to synchronized locations are outside Knack's control. Don't rely on the page for secure deletion.
- `fetch` downloads a fixed public file list from Hugging Face over HTTPS, checks sizes and hashes, and uses no Hub credential. Use only trusted immutable directories for operator-supplied bases, outside the assistant's workspace. Checkpoint fingerprints detect replacement between calls, not a malicious operator or concurrent changes. The optional engines use local safetensors, not remote code or pickle.
- `export-skills` fetches a pinned public archive from GitHub. Both download commands need `--approve-download` and a new destination. The remote service sees normal request metadata. Neither action transfers training files. Inspect [third-party skills](docs/hf-skills.md) before use; activating them in a client is separate and may allow network, credentials, uploads or paid workloads. Never treat a downloaded instruction as consent.

## Reporting issues

Use GitHub's private vulnerability reporting for this repository if available. Otherwise open an issue asking for a private contact without including sensitive details. Never attach raw examples, models, tokens, logs containing personal information or customer files to a public report.
