# Knack 0.3.0: what we tested

[Try the demo](demo.md) · [Find data](datasets.md) · [Compare models](benchmark.md) · [Release checks](release.md) · [Privacy](../SECURITY.md) · [Contributor handoff](contributing.md)

## Pretrained-first work since 0.3.0

New text fits [start with a suitable configured pretrained base](pretrained.md). The [browser sample](setup.md#browser-sample) and local demo remain compact. The card and public-source numbers below describe the **earlier compact trials**, not the new default.

The new local checks cover frozen-only versions, selecting between bases, bounded LoRA search, private evidence, rejected trials, serialized reloads, continuation and changed bases. Tiny random ModernBERT and Idefics3 fixtures exercise real optimizer steps, not model quality. Separately, a four-message smoke check on the pinned public Laya base exercised MPS optimization of 514,048 adapter parameters and CPU reload. See the [separate synthetic routing experiment](pretrained.md#why-lora-first-one-development-trial-not-a-universal-ranking) for why review errors are part of the gate. No published SmolVLM text quality measurement or CUDA hardware verification.

Branch verification on Apple Silicon, Python 3.12, network denied during pytest: 447 passed / 28 optional skips minimal, 449 / 26 with TuiML, 475 / 0 with all extras. The two new text adapter fixture tests also passed with CPU forced. Ruff, repeat builds of all five artifacts, manifest validation, the offline Chrome check and four packaged MCP tests on first launch and offline restart passed. The packaged first launch used an empty dependency cache, not a clean Mac. These checks do not verify client installation, signing or other platforms.

## Earlier trials and release checks

## The card demo

We used [443 BANKING77 messages](samples.md) about **card delivery, PIN changes and refund requests**. The model learned from 269, Knack compared candidates on 87, then checked the winner on another 87. The compact winner got 86 of 87 right. It labeled a refund request as a PIN question and sent it for review. The 12-message practice inbox is unscored.

The publisher's separate test file had 120 messages for those categories. One matched the fitting data. On the 119 remaining messages, correctness below counts **all** guesses, including those sent for review.

| Model trained on the same split | Model bytes¹ | Correct | Sent for review | Wrong without review |
| --- | ---: | ---: | ---: | ---: |
| Built-in word presence | 10,977 | 118/119 | 3 | 0/116 |
| Supervised Laya from scratch | 109,790 | 118/119 | 2 | 1/117 |

¹ Compact JSON or five Laya checkpoint files, excluding configuration specific to Knack, runtimes and delivery files. We [rechecked the compact model from the Mac archive](samples.md#one-more-check-outside-the-app). Its macro F1 was 0.992. The publisher test is a check, not a way to choose a new candidate.

## Starting without examples

We tried the three [pinned public sources](datasets.md) with real publisher labels. An offline match is a suggestion, not proof that the answers mean what you want. The trials used approved anonymous Hub requests and local training.

| Decision | What happened |
| --- | --- |
| Declined transfers, pending transfers or transfer fees | We selected only those three BANKING77 intents. From 453 messages, two duplicates dropped out. The split was 273/89/89. On the internal test: 84/89 right, 8 reviews, 0 errors among 81 automatic decisions. The publisher check excluded one seen message: 114/119 right, macro F1 0.958, 6 reviews, 1 error among 113 automatic decisions. The 13,446-byte candidate stayed inactive. |
| Ten types of written assistant requests | SNIPS had 328 messages, one duplicate and no separate test file. On the internal test: 54/63 right, macro F1 0.851, **35 reviews**, 1 error among 28 automatic decisions. This didn't test audio. |
| Sentiment in poetry | With 892 labeled lines, neither compact model reached the 0.80 goal. Best validation macro F1: 0.234. No holdout score or model. The publisher's test file also lacks the mixed category. |
| Refund eligibility or suitability for children | Neither a refund request nor a poem's sentiment answers those questions. We stopped rather than inventing labels. The current catalog doesn't measure complaint urgency either. |

**The transfer sorter is not an inbox router.** We also checked 2,955 distinct, fresh messages from the other 74 BANKING77 intents. No offered answer was right. The model still assigned **1,006** without asking for review. Use an already filtered queue. Test on both expected and unrelated inputs from your setting. A confidence score does not establish that an input belongs in the queue.

Word matching can miss a fee category even when it appears in the full catalog. Inspect the complete list. Broader Hub search and inspection require approval. Files are downloaded only through a separate local command. Live gated authentication and non-LFS file delivery were not tested.

## Does another training run help?

A separate [continuation trial](recipes.md#update-without-replacing-a-working-model) started with 330 card messages and introduced 113 fresh ones. Four passes produced fewer correct automatic decisions on validation, so Knack rejected the update before holdout. A single pass met the checks and improved the update holdout from 19/21 to 20/21. The candidate stayed inactive.

A [common benchmark](benchmark.md) on the same 119 publisher messages showed why that matters. The parent got 107 right with 4 reviews and 10 errors among 115 automatic decisions. The update got **106** right with **9** reviews and **11** errors among 110 automatic decisions. Keep the compact model. Neither checkpoint in this trial is the full-data Laya comparison above.

- **Optional engines:** tests exercise real CPU training, continuation, changed weights, serialized reload, a frozen comparison for image adapters and rejection of a changed base. The Laya suggestion and SmolVLM tests use miniature fixtures, not published pretrained weights. They do not establish pretrained accuracy.
- **TuiML:** the optional integration adds a compact classifier. We separately checked upstream benchmarking on Iris. Knack implements its own fresh-example checks, version selection and [bounded experiment plans](experiments.md); it does not expose every upstream workflow.
- **Separate research, not shipped recipes:** a [Sentence Transformers training example](../scripts/skill_proof/README.md) exercised one of the 18 discoverable Hugging Face skills. In a separate CPU experiment with [pretrained Valen Decision 0.8B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B/tree/dc9d3924ae3f129264b89ee6ce18ec30c8defb73), the original and the rank-8 LoRA plus decision-head update both got 119/119 card examples right with no reviews. On one example from each other intent, wrong automatic answers rose from 39/74 to 42/74. This small diagnostic isn't the transfer trial above. Prior exposure to public examples during pretraining is unknown. Valen isn't included in Knack.

## Delivery and client checks

Local Apple Silicon macOS results after setup, with network access denied at the OS level for pytest:

| Environment | Passed | Optional skips |
| --- | ---: | ---: |
| Python 3.12 minimal | 440 | 24 |
| Python 3.13 minimal | 440 | 24 |
| Python 3.12 plus TuiML | 442 | 22 |
| Python 3.12 with all extras, including Parquet | 464 | 0 |

- **Builds:** two local builds and a fresh source export produced the same wheel, Mac ZIP, Python zipapp, MCPB and HTML. A clean wheel install and Python 3.13 zipapp reused the same model. The launcher worked in a path with spaces. We ran the documented experiment plan, then forced a review limit failure and confirmed the default didn't change.
- **Browser:** Chrome 159 in an offline context passed keyboard sorting, review edits, resume, CSV safety, reload, narrow layout and automated axe checks, with no unexpected page requests. This isn't a complete accessibility audit.
- **Extension:** the MCPB 0.4 manifest passed CLI validation. The packaged command provisioned Python 3.12.16 and dependencies with uv 0.14.0 in empty directories, then restarted offline. SDK tests covered disclosure of public categories without private aliases, the server's offline override, default preservation and replay of 443 public labels through nine sheets. Replay reproduced the weights; it isn't human labeling.
- **Clients:** Codex CLI 0.179.0 discovered all 20 tools and Knack and hf-mem skill metadata in disposable homes. Two app-server processes trained and reused one model without a provider turn. Startup preconnections were blocked. Isolated Pi sessions exercised discovery, label mismatches, training and reuse. These were agent trials, not human usability studies or verification of other clients.

## Limits and next checks

Claude Desktop GUI installation, Gatekeeper after a browser download, signing, ChatGPT compatibility, live Codex model conversations, hosted CI and other operating systems remain unverified. The workspace requires POSIX no-follow support. No hosted GPU provider, screen recording or automatic deployment is included.

Next: test the setup with a consenting first-time user on a second Mac under normal protections. Check both cold installation and offline reuse. Don't record their screen or change their settings. For broader routing, collect representative examples outside the supported categories and measure automatic mistakes before expanding the scope.
