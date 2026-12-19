<img src="assets/knack.svg" alt="" width="76" height="76">

# Knack

**A small model for that one thing you do a thousand times.**

Tell your assistant what you keep sorting. Knack learns from real decisions, shows you what it got wrong and gives you a model you can keep using after you close the chat.

> “Sort my support messages into delivery, PIN and refund questions. Leave anything uncertain for me.”

## Try it in a browser

Open **Try-Knack.html** from a [demo build](docs/setup.md#build-from-source). Choose **Try 12 examples** and then **Sort messages**. Check the six flagged messages and save a CSV. The trained model lives inside the file. You can disconnect from the internet and use it again.

No Knack account, Python installation or technical knowledge required for the browser demo. Only open a file you trust. This is a private preview, not a published download.

## Teach it a new job

1. **Describe the decision.** Connect the [local tools](docs/setup.md) and tell your assistant which answers are allowed. Or ask it to try the public example first. There's also a [Mac launcher](docs/setup.md#mac-demo).
2. **Show it how you decide.** Choose a folder of past decisions, or ask for a [private review sheet](docs/review.md). Knack can find supported files in that folder. Fill in only the choices you know. No need to paste the messages into chat.
3. **Check the mistakes.** Knack compares small models on your CPU. It holds back examples for a separate test. If the winner misses your goal or asks for help on every example, you get a report instead of a new model.
4. **Take it with you.** Open `Sort.html` from the saved model folder, or copy `model.json` and `predict.py` together. In a fresh chat, ask the assistant to run a whole file without retraining. You can [test the same model on new decisions](docs/assessment.md).

From a checkout with [uv](https://docs.astral.sh/uv/getting-started/installation/), build the sample yourself:

```sh
uv run --locked knack demo --interactive
```

The first install may download Python and packages. The default sorter needs **no pretrained weights, GPU or per-message AI service**.

## What worked in testing

The demo learned from a three-category subset of [BANKING77](docs/samples.md): 269 messages for training, 87 for model selection and 87 for testing. Its **10,977-byte** model got **86 of 87** test messages right. It mistook one refund for a PIN question and flagged it for review. The practice inbox is separate and has no accuracy score.

On a second check using the official test file, both the default sorter and an optional Laya model trained from scratch got **118 of 119** unseen messages right. Only the default sorter flagged its error. These results are about three categories, not all 77 topics or your files.

## Other ways to use Knack

| What you have | What you can do |
| --- | --- |
| Text and human decisions | Compare compact classifiers, optionally including TuiML. Start with ten distinct messages per category, preferably many more. |
| Text but no labels | Ask for a blank review sheet. With a separate local Laya checkpoint, get [System 1 suggestions](docs/recipes.md#suggest-choices-without-training) without fitting anything. Suggestions are never labels. |
| Two to six fixed text categories with verified labels | [Train your own small Laya classifier](docs/recipes.md#train-a-fixed-choice-text-model) from scratch and keep the checkpoint. |
| Labeled images and a local SmolVLM base | [Fine-tune an image sorter](docs/recipes.md#fine-tune-an-image-sorter) with LoRA. Keep the adapter and the matching base. |
| A task outside these recipes | [Search 18 official Hugging Face skills](docs/hf-skills.md) offline. Export only what you want to inspect and use manually. |

Optional engines require extra setup. The frozen Laya and SmolVLM workflows have been exercised with test checkpoints, not evaluated for quality with the public pretrained weights. No GPU provider, recording or automatic public dataset search is built in.

**Local models don't make the chat private.** File names, counts and anything you type may reach your assistant provider. Knack's tools omit private messages and replace private label names with numbers. Models can reveal vocabulary. [Privacy and limits](SECURITY.md)

[Walkthrough](docs/demo.md) · [Setup](docs/setup.md) · [Evaluation](docs/learning.md) · [Verified clients and gaps](docs/status.md) · [Contribute](CONTRIBUTING.md)

Knack is independent and [MIT licensed](LICENSE). The sample adapts PolyAI data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Third-party notices](THIRD_PARTY_NOTICES.md)
