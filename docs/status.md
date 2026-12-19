# Handoff: Knack 0.2.0 private preview

[Mission](mission.md) · [Interfaces](contributing.md) · [Release checks](release.md) · [Privacy](../SECURITY.md)

## What to try

- Open **Try-Knack.html**. The prebuilt public sorter needs only a browser. To train, use the [Mac demo, terminal or local assistant](setup.md) with a dedicated folder. A passing compact model exports its own standalone **Sort.html**, plus JSON weights and a standard-library Python runner.
- For a new decision, use approved local examples, a named lesson or a [private review sheet](review.md). Keep the same review scope and column selection for that decision. Training never automatically picks up corrections from another review. Older unscoped sheets must be recreated.
- Check the saved version against [fresh labels](assessment.md), without refitting. Version 0.1 compact models still run but lack the required index. If the quality goal fails, inspect the reason in the report; there is no new model.
- [Optional CPU engines](recipes.md) add fixed-choice text training, general text suggestions from an operator-provided base, and image LoRA. Only text models using the compact recipes export standalone HTML. [Hugging Face skill search](hf-skills.md) is offline. Downloads are explicit separate actions, not assistant tools.

## Evidence, not promises

Local Apple Silicon macOS checks for this version:

| Environment | Result |
| --- | --- |
| Minimal Python 3.12 and 3.13 | 186 passed, 14 optional skips on each |
| Python 3.12 plus TuiML | 188 passed, 12 optional skips |
| Python 3.12 plus TuiML, System 1 and vision | 200 passed, including real CPU training, restart and change-detection checks |

The pytest runs used OS network denial after dependency setup. Browser automation separately used Chrome 159 in an offline context, with no unexpected page requests: keyboard sorting, 320px layout, review edits, resume, UTF-8 and invalid inputs, CSV quoting and formula escaping, and automated axe checks. This is neither a complete accessibility audit nor a human usability study.

**Public text comparison.** Both the compact winner and the supervised Laya classifier got 86 of 87 internal holdout examples correct. On the [separate official test file](samples.md#one-more-check-outside-the-app), one of 120 examples matched the fitting data. Neither model was retrained on the test file.

| Frozen model | Model files¹ | Correct out of 119 | Sent for review | Wrong without review |
| --- | ---: | ---: | ---: | ---: |
| Built-in word presence | 10,977 bytes | 118 | 3 | 0 of 116 |
| Supervised Laya from scratch | 109,790 bytes | 118 | 2 | 1 of 117 |

¹ Compact JSON or the five checkpoint files, not runtimes, reports or delivery files. These are three categories only. The sample does not measure all of BANKING77, a user's data or the pretrained models. Keep the compact model as the default.

**Optional engines.** The tests use a miniature Laya checkpoint for frozen decisions and an Idefics3 model with synthetic color images for vision. They exercise actual scoring, LoRA updates, failure and success gates, adapter-only export and reload, exact pixel deduplication and changed-base rejection. They do not establish generalization. Public pretrained weights have not been downloaded or benchmarked. The supervised Laya comparison above is separate: it learns from actual labeled text and needs no such weights.

## Delivery and client checks

- The Mac ZIP launched from a path with spaces; the isolated wheel, zipapp and standalone Python runner worked offline. Two builds produced identical archives, browser sample and wheel. MCPB 0.4 validated with the 2.1.2 CLI. The unsigned extension's uv command provisioned Python 3.12.16 and packages from empty directories with uv 0.14.0, then passed offline. With uv 0.8.16 a cold Python fetch timed out here, although a preinstalled Python worked.
- Actual SDK stdio tests cover all 14 tools across the appropriate environments. The packaged default server also replayed 443 original public decisions through nine blank sheets across restarts, reproduced identical weights and sorted another batch. This is scripted replay, not new labeling or an accuracy test.
- In two fresh Pi conversations, the Knack skill and local MCP tools built the public sorter from a plain-English request, then found and reused the same version, writing a second matching CSV with six of twelve rows flagged. Skill search found `hf-mem`. These were bounded agent trials with public data, not observed first-time users or cross-family verification.
- Codex CLI 0.179.0 app-server used disposable home/configuration directories with networking denied. It discovered all 14 tools, trained in one process and reused in another. It also discovered the Knack and exported `hf-mem` Markdown. No Codex model turn or third-party skill execution. All 18 exported skills and their resources were checked against the pinned upstream tree.
- Independent task sessions caught accidental label reuse across reviews, earlier lesson labels in chat summaries, image path issues and unclear first-use instructions. Regression coverage now checks both response channels, scopes and file identity, skipped unlabeled images, and explanations when all examples need review.

## Limits and next work

Not verified: Claude Desktop installation UI, macOS quarantine after browser download, signing, ChatGPT compatibility, hosted CI, Windows or other operating systems. POSIX no-follow operations are required. No hosted GPU job, screen recording, background upload or external dataset search. The private draft is not a public release.

Next: with separate approval, verify the pinned pretrained bases on suitable licensed examples and measure setup, memory, latency, errors and review burden. Observe a consenting first-time user on a second Mac with non-sensitive data and normal OS protections. Check both cold setup and later use without a chat. Don't record their screen or change their settings for them.
