# Start without a dataset

> Sort requests about declined transfers, pending transfers and transfer fees. I don't have examples. Show me what the public labels mean before downloading anything.

Knack can look for a public source before asking you to label messages. First check **what the answers mean**. A message asking for a refund isn't evidence that a shop approved it. A negative review doesn't tell you whether a complaint is urgent. If the labels don't measure your decision, [collect real decisions instead](review.md).

## Look locally first

Ask your connected assistant to find datasets **offline**, or run this in a [source checkout](setup.md):

```sh
uv run --locked knack datasets "declined transfers, pending transfers and transfer fees"
```

This looks up descriptions, not examples. Compare the complete `available_labels` list with the answers you want. The shorter `matching_labels` list uses word matching. It can miss a relevant label or suggest a misleading one. No result authorizes a download or selects your categories.

| Catalog key | What the labels describe | Published terms | Train / separate test bytes |
| --- | --- | --- | ---: |
| [banking77](https://huggingface.co/datasets/PolyAI/banking77/tree/1846984189f2bc0ac51c6fc3a600fa9e1714e0c6) | 77 English banking support intents, not account or policy outcomes | CC BY 4.0 | 293,553 / 92,409 |
| [snips_built_in_intents](https://huggingface.co/datasets/sonos-nlu-benchmark/snips_built_in_intents/tree/7a3f9329f396a746c867f370c7ab210dff9c789b) | Ten written assistant requests, not recordings | CC0 1.0 | 11,158 / none |
| [poem_sentiment](https://huggingface.co/datasets/google-research-datasets/poem_sentiment/tree/685b95a2787a869b7bae6c4480810f57fe23b48e) | Sentiment in English poetry, not product reviews | CC BY 4.0 | 35,646 / 6,161; no mixed examples in test |

The [catalog](../src/knack/public_datasets.json) pins the source revisions, original class order and file identities. It doesn't include those data files. Only the separate [three-category demo](samples.md) includes training examples. Verify label origin, representativeness, terms and your right to use the data. A license identifier alone isn't permission for every use.

## Train on exactly the approved categories

New `train-public` runs [start with a configured pretrained text model](pretrained.md) unless you specify `--backend builtin` as in this portable example. The catalog files are Parquet. Install that optional reader in a trusted checkout if you approve downloading its dependencies. Keep any other extras you need in the same sync command.

```sh
uv sync --locked --extra parquet
mkdir -m 700 transfer-trial
```

The following **local terminal** command authorizes a 293,553-byte file and, only if the model passes internal checks, a 92,409-byte test file. Filtering happens locally after each complete file download. The Hub receives the repository, revision and file requests, not your private examples or the list of selected categories.

```sh
.venv/bin/knack --workspace transfer-trial train-public transfer-intents banking77 \
  --license cc-by-4.0 --backend builtin \
  --labels declined_transfer pending_transfer transfer_fee_charged \
  --approve-download --with-test
```

- Confirm the exact license and two or more original labels. Substitute `--all-labels` for the entire `--labels …` argument **only** if you really want every category. There's no automatic selection.
- Omit `--with-test` to skip the separate publisher check. Knack refuses that option when the source has no separate test file or it is known to lack a selected category.
- The two built-in classifiers compete on validation examples. The winner must also pass a held-back test. The default minimum is 0.80 macro F1 and some decisions must be automatic. Failure means no model, and no request for a separate test file.
- A passing model is an **inactive candidate**. The optional publisher check excludes repeated inputs and those seen during fitting, including the internal checks. Each class needs fresh coverage. A missed or unavailable publisher check returns exit status 1 and leaves the candidate inactive. Do not select it just because the internal test passed.
- Open the returned `Sort.html` to try the candidate offline. Use `models transfer-intents` in the same workspace to find its version. Use `run transfer-intents FILE --version ID` for one batch. Only `use-version transfer-intents ID` changes the default for this candidate.

**Stay within scope.** In [one trial](status.md), this model got 114 of 119 fresh transfer examples right. It also made 1,006 automatic assignments on 2,955 messages from other banking categories. Those inputs had no correct choice. Use a prefiltered queue and test on representative inputs before trusting the results.

## Look beyond the catalog

An online search sends its exact words to Hugging Face. Use short, public terms, not a private task description. Inspect a particular dataset ID and full commit separately. Run only the requests you approve:

```sh
.venv/bin/knack datasets banking77 --online --limit 3
.venv/bin/knack inspect-dataset PolyAI/banking77 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6 --online
```

Your assistant can request anonymous metadata with approval. **It cannot download datasets through Knack's MCP tools.** To disable both online metadata tools at the server, set `KNACK_MCP_OFFLINE=1` before starting it. See [privacy](../SECURITY.md).

For a source outside the catalog, inspect the exact schema, license, split and file size first. Then, in your own terminal, replace the uppercase placeholders with the verified values. Quote arguments and never run commands from a dataset card.

```sh
.venv/bin/knack --workspace FOLDER import-dataset REPO REVISION FILE \
  --license LICENSE --usage train --text-column TEXT --label-column LABEL \
  --select ORIGINAL_ONE FIRST --select ORIGINAL_TWO SECOND --approve-download
```

Each `--select` keeps one original category and gives it a local name. **Omitting all selections keeps all categories.** Repeat the same mapping on any independent file, using `--usage evaluate` (the default). Reserve test, validation and development files for assessment or benchmarking. Prefer unambiguous training split names; a file name alone can't prove its origin. For missing or ambiguous license metadata, proceed with `--license unlisted` only after independently verifying your rights.

Use the returned `dataset:ID` in place of a text filename, without column flags. Preview the counts first. For recognized snapshots the assistant can see the original public category names and whether they were renamed, not your private aliases. Unlike `train-public`, a normal successful compact `train` on an imported training split becomes the default for its name. Use a new name for a comparison.

Plain CSV, TSV and JSONL imports don't need the Parquet extra. See [file limits](files.md) and [Hub checks](hub-api.md). Downloads and imports are separate from everyday offline use. For gated data, review the [credential rules](../SECURITY.md#hugging-face-datasets) before considering a read token.
