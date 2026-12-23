<img src="assets/knack.svg" alt="" width="76" height="76">

# Knack

**Turn a task you keep asking AI to do into a small model you own.**

Describe a sorting decision in plain English to an assistant you already use. Knack helps you find relevant public examples or learn from your own decisions, compares small models on your computer and shows you where the winner makes mistakes. Keep the model and run it again without a chat request for every item.

> “I get the same three kinds of support messages every day: card delivery, PIN changes and refund requests. Can you build me a sorter? Flag anything uncertain so I can check it.”

Knack is open source. The demo needs no Knack account, GPU or pretrained download. For new text tasks, [start with a configured pretrained model](docs/pretrained.md), or explicitly choose a compact sorter. It works with [local MCP clients](docs/setup.md). The focus today is classification: sorting messages, flagging items for review and routing work into known categories.

## Try it

**In a browser:** open **Try-Knack.html** from a [trusted build](docs/setup.md#build-from-source). Choose **Try 12 examples → Sort messages**. Check the six flagged messages and save a CSV. The trained model lives inside the file. No installation, connection or technical knowledge required.

**In an assistant:** [connect Knack](docs/setup.md), then ask it to try the public example above. Close the chat and ask in a new one: “Use my saved card-mail model on demo:inbox without training again.” [Full walkthrough](docs/demo.md)

**From source:** in this checkout with [uv](https://docs.astral.sh/uv/getting-started/installation/), run:

```sh
uv run --locked knack demo --interactive
```

Setup can download Python and packages. The demo trains offline on public examples and writes its model, report and CSV under **Knack Demo → Knack Results**. A repeat demo won't replace your existing default.

## You don't need a dataset to get started

1. **Describe the decision.** Which answers are allowed? Which mistakes matter most? When should a person step in?
2. **Check the examples.** Knack can [suggest public labels offline](docs/datasets.md), check a [file you choose](docs/files.md), or prepare a [private review sheet](docs/review.md). A refund *request* isn't proof someone *qualifies* for a refund. If the labels don't answer your question, use real decisions instead. Online searches need approval; dataset downloads are a separate terminal step.
3. **Measure first.** Knack checks a frozen model before training. If needed, it tries small LoRA updates on your computer and compares them on validation examples. Only one finalist reaches the held-back test. If it fails, you get a report instead of a new model.
4. **Keep it.** Try an inactive pretrained candidate by version, with the same base. Explicit compact exports also include a standalone `Sort.html` and Python runner. You can [check fresh decisions](docs/assessment.md), [compare versions](docs/benchmark.md) and [switch back](docs/recipes.md#update-without-replacing-a-working-model).

For example, try this **offline** lookup before approving any data transfer:

```sh
uv run --locked knack datasets "declined transfers, pending transfers and transfer fees"
```

The [worked example](docs/datasets.md#train-on-exactly-the-approved-categories) uses just those three categories from a 77-category dataset. It leaves the resulting model inactive until you select it.

## What worked in testing

The card demo used [443 public BANKING77 messages](docs/samples.md): 269 for training, 87 for selection and 87 for testing. The **10,977-byte** model got **86 of 87** test messages right. It mistook one refund request for a PIN question and flagged it for review. The practice inbox is separate and has no accuracy score.

On the publisher's separate test file, the same model got **118 of 119** fresh messages right. It flagged three, including its only mistake. All 116 automatic decisions were correct **within these three topics**. Unrelated messages can still get confident wrong answers. [See the evidence and limits](docs/status.md).

## Other ways to use Knack

| Goal | How |
| --- | --- |
| Learn from labeled text | [Choose a local pretrained model](docs/pretrained.md) or [compare compact classifiers](docs/learning.md). Start with ten distinct messages per category, preferably many more. |
| Get suggestions before training | Use an approved local Laya checkpoint for [fixed-choice suggestions](docs/recipes.md#suggest-choices-without-training). Suggestions never count as confirmed labels. |
| Improve a saved model | [Continue a saved version](docs/recipes.md#update-without-replacing-a-working-model) with fresh verified labels, compare with the parent and keep the original. |
| Repeat a comparison | [Run a bounded local experiment](docs/experiments.md) with limits on errors and review work. No arbitrary code or automatic deployment. |
| Explore a different task | [Search 18 Hugging Face skills](docs/hf-skills.md) offline. Export only what you want to inspect and use manually. |

Optional engines require additional setup. The image adapter needs its matching base. Knack doesn't include hosted GPU providers, screen recording or an always-on service. [Verified clients and gaps](docs/status.md#delivery-and-client-checks)

**Local training doesn't make chat private.** File names, counts, selected public labels and anything you type can reach your assistant provider. An approved online lookup sends search terms or a dataset ID and revision to Hugging Face. Knack's tools omit private messages and mask private label names. Models can reveal vocabulary. [Privacy and offline controls](SECURITY.md)

[Setup](docs/setup.md) · [Demo](docs/demo.md) · [Data](docs/datasets.md) · [Testing](docs/status.md) · [Contribute](CONTRIBUTING.md)

Knack is independent and [MIT licensed](LICENSE). The sample adapts PolyAI data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Third-party notices](THIRD_PARTY_NOTICES.md)
