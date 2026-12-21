# Licensed banking-message demo

Knack's `demo:history` sample is a small, labelled slice of BANKING77, a dataset published by PolyAI. The upstream source is `banking_data/train.csv` in [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data), revision `9d081458ff52e53cf7e848f414e6e9344e4e6696`. BANKING77 is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

**Attribution:** BANKING77 dataset by PolyAI, licensed under CC BY 4.0. This sample is adapted from BANKING77. No endorsement by PolyAI is implied. The license requires attribution, a link to the license, and indication of changes; this notice and `src/knack/samples/source.json` supply those details. The dataset's license and attribution apply to the adapted labelled history. The original, unlabelled illustrative inbox messages were written by Knack contributors and dedicated to the public domain under CC0-1.0; they are for inference demonstration only, not training or evaluation data.

`history.csv` retains only source categories `card_arrival`, `change_pin`, and `request_refund`, mapped respectively to `Delivery`, `PIN`, and `Refund`. The refresh script strips surrounding whitespace, skips empty messages, and deduplicates text/label pairs. It accepts an existing download only when its SHA-256 matches the exact upstream source digest recorded in `source.json`:

```sh
uv run python scripts/refresh_sample.py /path/to/banking77-train.csv
```

The script reads locally and works offline; it does not download data. `inbox.csv` contains twelve original unlabeled illustrative inputs, including ambiguous and low-signal messages. Those are only suitable for prediction demonstrations. Consult `source.json` for machine-readable provenance, license and transformation details. The dataset is described by Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) (2020).

## One more check outside the app

The app compares candidates using only partitions of the upstream **training** file. To check the frozen winner once more, download the original [test CSV](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data/test.csv) without reformatting it. Train the demo first, then run:

```sh
uv run --locked python scripts/check_reference.py "path/to/model.json" "path/to/test.csv"
```

The script checks the source digest, filters the same three categories and excludes normalized matches against the entire bundled history and earlier test rows. It never retrains. The v0.3 compact demo reproduced the original result: 119 messages remained after one exclusion. The top guess was correct on 118; the only error was a refund message scored as PIN. Three messages went to review, including that error. These are results on a narrow three-way problem, **not** all 77 categories or a promise about future email.
