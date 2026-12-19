<img src="assets/knack.svg" alt="" width="76" height="76">

# Knack

**A small model for that one thing you do a thousand times.**

Tell your assistant what to sort. Knack learns from past decisions, tests itself on messages it hasn't seen and saves a model you can take with you. No Knack account. No technical knowledge required for the guided demo.

> “Sort my support messages into delivery, PIN and refund questions. Leave anything uncertain for me.”

This first release does **one job: text classification on your computer**. It trains real models on a CPU. It doesn't fine-tune a chatbot or send each row to an AI service.

## Try it without sharing a file

Get the [demo files](https://github.com/sankalp-nagaonkar/Knack/releases) or [build them from source](docs/setup.md#build-from-source).

- **Mac:** Unzip `Knack-Mac-demo.zip` and open **Try Knack.command**. It uses an existing Python 3.12 or 3.13. Try typing *How do I change my PIN?* The launcher needs no network or account.
- **Claude Desktop on Mac:** [Install the experimental extension](docs/setup.md#claude-desktop-on-mac) and ask **“Try Knack with the public sample. Show me what it got wrong.”**
- **Codex:** [Connect the local tools](docs/setup.md#codex) and ask the same question. In a new conversation, ask **“Use card-mail on demo:inbox. Don't retrain it.”**

Prefer the terminal? From this checkout, with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv run --locked knack demo --interactive
```

## What you get

The demo learns from 443 public [BANKING77](docs/samples.md) messages in three categories. The selected model is **10,977 bytes**. Its first choice was right on **86 of 87** held-out messages. The wrong guess went to review. That's a small, deliberately narrow test, not a result for all 77 topics or your inbox.

Open **Knack Results** in your chosen folder:

| File | What it's for |
| --- | --- |
| A fresh CSV | Every new message, the suggested category and whether to check it. The input stays untouched. |
| `model.json` and `predict.py` | Learned weights and a runner. Copy the pair to another computer with Python. No Knack or assistant needed. |
| `report.json` | Where the labels came from, how the candidates compared and which mistakes the model made. |

## Teach it your task

Put a copy of your past decisions in a dedicated local folder. Knack recognizes common message and category columns in CSV, TSV and JSONL. Have only messages? Start with a text file and [review a few rows at a time](docs/demo.md#starting-without-labels). You can also give your assistant real examples you are comfortable sharing in chat.

Knack checks for at least ten distinct examples per category. That's enough to try, not enough to promise good results. It keeps validation separate from testing. If the quality target is missed, you get the evidence rather than a new model.

**Local models don't make the chat private.** File names, aggregate results and what you type may reach your assistant provider. Message text stays out of Knack's tool results. Keep the model private too: its vocabulary can reveal words from the input. [Privacy and limits](SECURITY.md)

[Demo walkthrough](docs/demo.md) · [Setup and client support](docs/setup.md) · [How models are chosen](docs/learning.md) · [Contribute](CONTRIBUTING.md)

Knack is independent and [MIT licensed](LICENSE). The optional training engine uses [TuiML](https://github.com/tuiml/tuiml). The sample adapts data by PolyAI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Third-party notices](THIRD_PARTY_NOTICES.md)
