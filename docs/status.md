# Handoff: v0.1.0 demo

This page records verified scope, not aspirational marketing. Update it when changing a boundary. [Mission](mission.md) · [Contracts](contributing.md) · [Release checks](release.md)

## Working

- Local CPU text classification. Built-in models compare word presence and adjacent-word counts. Optional TuiML 0.2.0 uses the same portable output format. The 443-message public demo and a separate illustrative inbox work without a user dataset.
- Eight local MCP tools support discovery, examples in chat, private review sheets, correction history, evaluation, version listing and single-call batch use. The CLI and zipapp share the workflow. Versioned weights and the runner work independently.
- Evaluation excludes normalized duplicates before selecting on validation and checking one frozen model on holdout. The [sample audit](samples.md) describes a second check on the original public test file. Neither test estimates the performance of a different task.

## Verified locally

- Apple Silicon macOS, Python 3.12 with and without TuiML; minimal Python 3.13. CLI, real stdio sessions, restart, private-field redaction, negative cases and isolated `python -I -S` prediction.
- Mac archive extraction and interactive launcher in a path with spaces, with networking denied. The unsigned MCPB validates using the 2.1.2 CLI. Its configured uv command provisioned Python 3.12 and dependencies from empty caches, then ran offline with networking denied. This exercises the bundle, not the Claude UI.
- Codex CLI 0.179.0 app-server MCP client, temporary configuration, networking denied: all eight tools discovered, trained in one process and reused in another. No conversation, login, or paid model call.

## Open verification and deliberate limits

- **Not yet verified:** Claude Desktop GUI installation, signed distribution, macOS quarantine behavior after a browser download, natural-language live chats, ChatGPT desktop, hosted CI and non-Mac operating systems. No browser-only connector. Windows workspace operations fail closed.
- No hosted trainer, external dataset search, pretrained decision weights, recording, language-model fine-tuning or GPU provider in this demo. Automatic discovery is scoped to local inputs and a bundled dataset. Confirm data rights, download sizes and any spend before adding an external integration.
- The sample is deliberately narrow. Labels are assumed genuine, not automatically verified. Review sampling is heuristic. Don't reuse the same holdout to justify repeated recipe changes. No production readiness or trademark clearance is implied.

## Next productive step

Verify the installation on a second Mac and run an observed first-time trial with a consenting user and non-sensitive input. Record confusion between categories, review burden, time to first usable result and what support the person needed. Do not capture their screen or use their data for training elsewhere.
