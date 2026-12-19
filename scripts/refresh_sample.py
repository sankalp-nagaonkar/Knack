#!/usr/bin/env python3
"""Regenerate the licensed sample history from an existing BANKING77 CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

EXPECTED_SHA256 = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"
LABELS = {
    "card_arrival": "Delivery",
    "change_pin": "PIN",
    "request_refund": "Refund",
}


def refresh(source: Path, output: Path) -> int:
    """Validate the immutable source digest and write deduplicated selected rows."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Source SHA256 mismatch: expected {EXPECTED_SHA256}, got {digest}")
    seen: set[tuple[str, str]] = set()
    rows: list[tuple[str, str]] = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            category = (row.get("category") or row.get("label") or "").strip()
            text = (row.get("text") or "").strip()
            if category in LABELS and text and (text, LABELS[category]) not in seen:
                seen.add((text, LABELS[category]))
                rows.append((text, LABELS[category]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing BANKING77 training CSV download")
    parser.add_argument("--output", type=Path, default=Path("src/knack/samples/history.csv"))
    args = parser.parse_args()
    print(f"Wrote {refresh(args.source, args.output)} licensed unique examples")


if __name__ == "__main__":
    main()
