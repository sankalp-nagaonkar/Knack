# Licensed banking-message demo

Knack's `demo:history` sample is a small, labelled slice of BANKING77, a dataset published by PolyAI. The upstream source is `banking_data/train.csv` in [PolyAI-LDN/task-specific-datasets](https://huggingface.co/datasets/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data), revision `9d081458ff52e53cf7e848f414e6e9344e4e6696`. BANKING77 is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

**Attribution:** BANKING77 dataset by PolyAI, licensed under CC BY 4.0. This sample is adapted from BANKING77. No endorsement by PolyAI is implied. The license requires attribution, a link to the license, and indication of changes; this notice and `src/knack/samples/source.json` supply those details. The dataset's license and attribution apply to the adapted labelled history. The original, unlabelled illustrative inbox messages were written by Knack contributors and dedicated to the public domain under CC0-1.0; they are for inference demonstration only, not training or evaluation data.

`history.csv` retains only source categories `card_arrival`, `change_pin`, and `request_refund`, mapped respectively to `Delivery`, `PIN`, and `Refund`. The refresh script strips surrounding whitespace, skips empty messages, and deduplicates text/label pairs. It accepts an existing download only when its SHA-256 matches the exact upstream source digest recorded in `source.json`:

```sh
uv run python scripts/refresh_sample.py /path/to/banking77-train.csv
```

The script reads locally and works offline; it does not download data. `inbox.csv` contains twelve original unlabeled illustrative inputs, including ambiguous and low-signal messages. Those are only suitable for prediction demonstrations. Consult `source.json` for machine-readable provenance, citation, license and transformation details.
