# Privacy and security

Knack is local software, not a security boundary around the assistant. Use a dedicated folder with copies of data you have permission to process. Don't use home, system, shared or cloud-synced folders. The local runtime needs no API keys. It does not open a network listener, record a screen, request paid compute or upload data. Initial runtime and package installation can use the network.

## What can leave your computer?

The assistant receives tool arguments and replies. Those can include file and model names, relative paths, counts, quality metrics, review row numbers and choices, and anything you type in chat. Even metadata can be sensitive. **Don't paste private examples into a cloud chat.** Tool descriptions are guidance, not access controls. Other tools in your assistant may have their own file or network permissions.

- Knack's MCP server takes its root only at startup. It doesn't expose a file reader. It numbers private file categories in summaries rather than returning their strings, even if a column was mapped incorrectly. The public demo and choices supplied in chat can include names.
- The CSV and full report stay local. Model vocabulary may contain identifying words, even without the source messages. Treat all generated files as sensitive. `.knack` includes local lessons, correction history and version receipts. These are not encrypted by Knack. See [removal instructions](docs/setup.md#remove-knack).
- Use a workspace only you control. Knack refuses linked files and directory traversal, checks model content against its local receipt and never deserializes pickle. A digest detects accidents; it doesn't authenticate files against someone who can change the entire folder. Don't import or execute an unknown model folder. CSV output prefixes possible spreadsheet formulas with an apostrophe. Keep spreadsheet protections enabled.
- A classifier can be confidently wrong, especially for unfamiliar topics or shifts in data. It has no authorization to send, delete, refund or act. Check decisions before taking action. Don't use this demo for consequential decisions about people.

## Reporting issues

Use GitHub's private vulnerability reporting for this repository if available. Otherwise open an issue asking for a private contact without including sensitive details. Never attach raw examples, models, tokens, logs containing personal information or customer files to a public report.
