"""One-way audit of a frozen demo model, not a step in model selection."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from knack.learning import _evaluate, normalized_key
from knack.sources import HISTORY, sample

TEST_DIGEST = "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"
LABELS = {"change_pin": "PIN", "request_refund": "Refund", "card_arrival": "Delivery"}


def audit(model: dict, test_file: Path) -> dict:
    if hashlib.sha256(test_file.read_bytes()).hexdigest() != TEST_DIGEST:
        raise ValueError("Use the original pinned BANKING77 test.csv, unmodified.")
    seen = {normalized_key(text) for text, _ in sample(HISTORY)}
    if set(model["labels"]) != set(LABELS.values()):
        raise ValueError("Use a model trained for the three-category card demo.")
    rows = []
    excluded = 0
    with test_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["category"] not in LABELS:
                continue
            key = normalized_key(row["text"])
            if key in seen:
                excluded += 1
                continue
            seen.add(key)
            rows.append((row["text"], LABELS[row["category"]]))
    return {"test_rows": len(rows), "excluded": excluded, **_evaluate(model, rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("test_file", type=Path)
    args = parser.parse_args()
    report = audit(json.loads(args.model.read_text(encoding="utf-8")), args.test_file)
    print(json.dumps(report, indent=2))
