#!/usr/bin/env python3
"""Combine first-pass and rescued physiochem satellite feature tables.

The rescue table can contain multiple candidate products per sample. This
script writes one clean modeling table by keeping the best row per sample_id:
higher 5x5 valid fraction first, then closer satellite time.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_INPUTS = [
    DATA_DIR / "physiochem_training_table.csv",
    DATA_DIR / "physiochem_rescue_training_table.csv",
]
DEFAULT_OUTPUT = DATA_DIR / "physiochem_combined_surface_training_table.csv"


def main() -> None:
    args = parse_args()
    rows = read_many_csv(args.input_csv)
    if not rows:
        raise SystemExit("No input rows found.")
    rows_read = len(rows)

    if args.max_product_gap_days is not None:
        rows = [
            row for row in rows
            if abs(parse_float(row.get("product_time_gap_days", "999999"))) <= args.max_product_gap_days
        ]

    best_rows = choose_best_row_per_sample(rows, args.selection_strategy, args.min_valid_fraction)
    rows_after_best = len(best_rows)
    if args.depth_class != "all":
        best_rows = [
            row for row in best_rows
            if row.get("depth_class", "").lower() == args.depth_class.lower()
        ]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_csv, best_rows)

    print(f"Wrote: {args.output_csv}")
    print(f"Input rows read: {rows_read:,}")
    if args.max_product_gap_days is not None:
        print(f"Rows within max product gap: {len(rows):,} (<= {args.max_product_gap_days:g} days)")
    print(f"Best rows retained before depth filter: {rows_after_best:,}")
    print(f"Selection strategy: {args.selection_strategy}")
    print(f"Depth filter: {args.depth_class}")
    print(f"Rows written: {len(best_rows):,}")
    print(f"Rows with valid_fraction_5x5 >= 0.5: {count_valid(best_rows, 0.5):,}")
    print(f"Rows with valid_fraction_5x5 >= 0.8: {count_valid(best_rows, 0.8):,}")


def read_many_csv(paths: list[Path]) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        if not path.exists():
            print(f"Skipping missing input: {path}")
            continue
        with path.open(newline="") as f:
            file_rows = list(csv.DictReader(f))
        print(f"Read {len(file_rows):,} rows from {path}")
        rows.extend(file_rows)
    return rows


def choose_best_row_per_sample(
    rows: list[dict[str, str]],
    selection_strategy: str,
    min_valid_fraction: float,
) -> list[dict[str, str]]:
    best: dict[str, tuple[tuple[float, float, int], dict[str, str]]] = {}
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id", "")
        if not sample_id:
            continue
        score = row_score(row, index, selection_strategy, min_valid_fraction)
        if sample_id not in best or score > best[sample_id][0]:
            best[sample_id] = (score, row)
    return [row for _, row in best.values()]


def row_score(
    row: dict[str, str],
    index: int,
    selection_strategy: str,
    min_valid_fraction: float,
) -> tuple[float, ...]:
    valid_fraction = parse_float(row.get("valid_fraction_5x5", ""))
    time_gap = abs(parse_float(row.get("product_time_gap_days", "999999")))
    if selection_strategy == "highest-valid":
        return (valid_fraction, -time_gap, -index)
    if selection_strategy == "closest-valid":
        return (1.0 if valid_fraction >= min_valid_fraction else 0.0, -time_gap, valid_fraction, -index)
    raise ValueError(selection_strategy)


def count_valid(rows: list[dict[str, str]], threshold: float) -> int:
    return sum(parse_float(row.get("valid_fraction_5x5", "")) >= threshold for row in rows)


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise SystemExit("No rows left to write.")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--selection-strategy",
        choices=["highest-valid", "closest-valid"],
        default="highest-valid",
        help=(
            "highest-valid chooses the cleanest 5x5 window first; closest-valid "
            "chooses the closest product that passes --min-valid-fraction."
        ),
    )
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument(
        "--max-product-gap-days",
        type=float,
        help="Only consider product/sample matches within this many absolute days.",
    )
    parser.add_argument(
        "--depth-class",
        choices=["Surface", "Bottom", "Mid", "all"],
        default="Surface",
        help="Keep only this depth class. Use 'all' to retain every depth.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
