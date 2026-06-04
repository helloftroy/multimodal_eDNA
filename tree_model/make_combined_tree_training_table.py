#!/usr/bin/env python3
"""Combine initial and rescue fish/satellite feature tables.

The output keeps one row per fish event. Rows must pass a valid-fraction
threshold, then the row with the smallest product time gap is selected. Ties
prefer the original extraction over rescue candidates.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
INITIAL_CSV = DATA_DIR / "tree_training_table.csv"
RESCUE_CSV = DATA_DIR / "tree_rescue_training_table.csv"
OUT_CSV = DATA_DIR / "tree_combined_training_table.csv"


def main() -> None:
    args = parse_args()
    initial_rows = load_rows(args.initial_csv, source="initial")
    rescue_rows = load_rows(args.rescue_csv, source="rescue")
    all_rows = initial_rows + rescue_rows

    selected, summary = select_best_rows(
        all_rows,
        args.valid_column,
        args.min_valid_fraction,
    )
    fieldnames = merged_fieldnames([args.initial_csv, args.rescue_csv], selected)
    write_rows(selected, args.out_csv, fieldnames)

    print(f"Initial rows read: {len(initial_rows):,}")
    print(f"Rescue rows read: {len(rescue_rows):,}")
    print(f"Total rows read: {len(all_rows):,}")
    print(f"Unique fish events seen: {summary['events_seen']:,}")
    print(f"Rows passing {args.valid_column} >= {args.min_valid_fraction:g}: {summary['valid_rows']:,}")
    print(f"Fish events with a valid row: {len(selected):,}")
    print(f"Selected from initial: {summary['selected_initial']:,}")
    print(f"Selected from rescue: {summary['selected_rescue']:,}")
    print(f"Fish events without a valid row: {summary['events_without_valid']:,}")
    print(f"Wrote: {args.out_csv}")


def load_rows(path: Path, source: str) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["selection_source"] = source
        if source == "initial":
            row.setdefault("rescue_reason", "")
            row.setdefault("rescue_rank", "")
            row.setdefault("original_product_name", "")
            row.setdefault("original_product_start_utc", "")
    return rows


def select_best_rows(
    rows: list[dict[str, str]],
    valid_column: str,
    min_valid_fraction: float,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    seen_events = {row.get("fish_event_id", "") for row in rows if row.get("fish_event_id")}
    best_by_event: dict[str, tuple[tuple[float, int, float], dict[str, str]]] = {}
    valid_rows = 0

    for row in rows:
        event_id = row.get("fish_event_id", "")
        if not event_id:
            continue
        valid_fraction = parse_float(row.get(valid_column), default=0.0)
        if valid_fraction < min_valid_fraction:
            continue
        valid_rows += 1

        gap_days = abs(parse_float(row.get("product_time_gap_days"), default=float("inf")))
        source_rank = 0 if row.get("selection_source") == "initial" else 1
        rescue_rank = parse_float(row.get("rescue_rank"), default=float("inf"))
        score = (gap_days, source_rank, rescue_rank)
        current = best_by_event.get(event_id)
        if current is None or score < current[0]:
            best_by_event[event_id] = (score, row)

    selected = [row for _, row in sorted(best_by_event.values(), key=lambda item: item[1]["fish_event_id"])]
    summary = {
        "events_seen": len(seen_events),
        "valid_rows": valid_rows,
        "selected_initial": sum(1 for row in selected if row.get("selection_source") == "initial"),
        "selected_rescue": sum(1 for row in selected if row.get("selection_source") == "rescue"),
        "events_without_valid": len(seen_events) - len(selected),
    }
    return selected, summary


def parse_float(value: str | None, default: float) -> float:
    try:
        if value in (None, "", "NA", "nan", "NaN"):
            return default
        return float(value)
    except ValueError:
        return default


def merged_fieldnames(paths: list[Path], selected: list[dict[str, str]]) -> list[str]:
    fields: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="", errors="replace") as f:
            reader = csv.DictReader(f)
            for field in reader.fieldnames or []:
                if field not in fields:
                    fields.append(field)
    for extra in ["selection_source", "rescue_reason", "rescue_rank", "original_product_name", "original_product_start_utc"]:
        if extra not in fields:
            fields.append(extra)
    for row in selected:
        for field in row:
            if field not in fields:
                fields.append(field)
    return fields


def write_rows(rows: list[dict[str, str]], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-csv", type=Path, default=INITIAL_CSV)
    parser.add_argument("--rescue-csv", type=Path, default=RESCUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--valid-column", default="valid_fraction_5x5")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    main()
