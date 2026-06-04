#!/usr/bin/env python3
"""Combine multiple tree-model training CSVs with matching columns."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    args = parse_args()
    inputs = sorted(args.input_glob.parent.glob(args.input_glob.name))
    if not inputs:
        raise SystemExit(f"No files matched: {args.input_glob}")

    fieldnames = merged_fieldnames(inputs)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with args.out_csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for path in inputs:
            with path.open(newline="", errors="replace") as f:
                for row in csv.DictReader(f):
                    writer.writerow(row)
                    rows_written += 1
            print(f"combined {path}")
    print(f"Wrote {rows_written:,} rows to {args.out_csv}")


def merged_fieldnames(paths: list[Path]) -> list[str]:
    fields: list[str] = []
    for path in paths:
        with path.open(newline="", errors="replace") as f:
            for field in csv.DictReader(f).fieldnames or []:
                if field not in fields:
                    fields.append(field)
    return fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
