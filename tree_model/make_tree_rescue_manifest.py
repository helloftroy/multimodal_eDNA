#!/usr/bin/env python3
"""Make an alternate-product manifest for low-quality/missing FWC FIM rows."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from make_tree_manifest import (
    CATALOGUE_CSV,
    DATA_DIR,
    FWC_FIM_CSV,
    TOP_SPECIES,
    FishEvent,
    load_fwc_events,
    load_olci_products,
    parse_utc,
)


ORIGINAL_MANIFEST = DATA_DIR / "tree_fwc_fim_olci_manifest.csv"
TRAINING_TABLE = DATA_DIR / "tree_training_table.csv"
OUT_CSV = DATA_DIR / "tree_fwc_fim_rescue_olci_manifest.csv"


def main() -> None:
    args = parse_args()
    original_rows = load_rows(args.original_manifest)
    training_rows = load_rows(args.training_table)
    fish_events = load_fwc_events(args.fwc_csv)
    products = load_olci_products(args.catalogue_csv)

    needs_rescue = identify_events_to_rescue(
        original_rows,
        training_rows,
        fish_events,
        args.valid_column,
        args.min_valid_fraction,
    )
    rescue_rows = build_rescue_manifest(
        original_rows,
        fish_events,
        index_products_by_day(products),
        needs_rescue,
        args.max_days,
        args.candidates_per_event,
    )
    write_manifest(rescue_rows, args.out_csv)

    by_reason: dict[str, int] = {}
    for reason in needs_rescue.values():
        by_reason[reason] = by_reason.get(reason, 0) + 1

    unique_products = {row["product_id"] for row in rescue_rows}
    events_with_candidate = {row["fish_event_id"] for row in rescue_rows}
    candidates_by_reason: dict[str, set[str]] = defaultdict(set)
    for row in rescue_rows:
        candidates_by_reason[row["rescue_reason"]].add(row["fish_event_id"])
    print(f"Original manifest rows: {len(original_rows):,}")
    print(f"Extracted training rows: {len(training_rows):,}")
    print(f"Events needing rescue: {len(needs_rescue):,}")
    for reason, count in sorted(by_reason.items()):
        print(f"  {reason}: {count:,}")
    print(f"Events with at least one rescue candidate: {len(events_with_candidate):,}")
    for reason, event_ids in sorted(candidates_by_reason.items()):
        print(f"  candidate events, {reason}: {len(event_ids):,}")
    print(f"Rescue manifest rows: {len(rescue_rows):,}")
    print(f"Unique alternate OLCI products: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def identify_events_to_rescue(
    original_rows: list[dict[str, str]],
    training_rows: list[dict[str, str]],
    fish_events: list[FishEvent],
    valid_column: str,
    min_valid_fraction: float,
) -> dict[str, str]:
    manifest_ids = {row["fish_event_id"] for row in original_rows}
    all_event_ids = {event.event_id for event in fish_events}
    training_by_event = {row["fish_event_id"]: row for row in training_rows if row.get("fish_event_id")}

    needs_rescue = {}
    for event_id in sorted(all_event_ids - manifest_ids):
        needs_rescue[event_id] = "not_in_initial_manifest"

    for event_id in sorted(manifest_ids - set(training_by_event)):
        needs_rescue[event_id] = "not_extracted"

    for event_id, row in training_by_event.items():
        try:
            valid_fraction = float(row.get(valid_column, "0") or 0)
        except ValueError:
            valid_fraction = 0.0
        if valid_fraction < min_valid_fraction:
            needs_rescue[event_id] = f"{valid_column}_lt_{min_valid_fraction:g}"
    return needs_rescue


def build_rescue_manifest(
    original_rows: list[dict[str, str]],
    fish_events: list[FishEvent],
    products_by_day: dict[datetime, list[dict[str, str]]],
    needs_rescue: dict[str, str],
    max_days: float,
    candidates_per_event: int,
) -> list[dict[str, str]]:
    original_by_event = {row["fish_event_id"]: row for row in original_rows}
    event_by_id = {event.event_id: event for event in fish_events}
    rescue_rows = []
    for event_id, reason in needs_rescue.items():
        original = original_by_event.get(event_id)
        event = event_by_id.get(event_id)
        if original is None and event is None:
            continue
        if original is None:
            original = base_row_from_event(event)
        fish_time = parse_utc(original["fish_time"])
        candidates = ranked_candidate_products(
            fish_time,
            products_by_day,
            original.get("product_name", ""),
            max_days,
        )
        for rank, (product, gap_days) in enumerate(candidates[:candidates_per_event], start=1):
            row = dict(original)
            row.update({
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "product_start_utc": product["start_utc"],
                "product_end_utc": product["end_utc"],
                "product_time_gap_days": f"{gap_days:.4f}",
                "product_before_fish": "yes" if product["start_dt"] <= fish_time else "no",
                "rescue_reason": reason,
                "rescue_rank": str(rank),
                "original_product_name": original.get("product_name", ""),
                "original_product_start_utc": original.get("product_start_utc", ""),
            })
            rescue_rows.append(row)
    return rescue_rows


def base_row_from_event(event: FishEvent) -> dict[str, str]:
    row = {
        "fish_event_id": event.event_id,
        "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fish_date": event.time.date().isoformat(),
        "fish_lat": f"{event.lat:.6f}",
        "fish_lon": f"{event.lon:.6f}",
        "gear": event.gear,
        "product_id": "",
        "product_name": "",
        "product_start_utc": "",
        "product_end_utc": "",
        "product_time_gap_days": "",
        "product_before_fish": "",
    }
    for _, short in TOP_SPECIES:
        value = event.targets[short]
        row[short] = f"{value:.6g}"
        row[f"{short}_present"] = "1" if value > 0 else "0"
        row[f"{short}_log1p"] = f"{math.log1p(value):.8g}"
    return row


def index_products_by_day(products: list[dict[str, str]]) -> dict[datetime, list[dict[str, str]]]:
    by_day = defaultdict(list)
    for product in products:
        dt = product["start_dt"]
        day = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
        by_day[day].append(product)
    return dict(by_day)


def ranked_candidate_products(
    fish_time: datetime,
    products_by_day: dict[datetime, list[dict[str, str]]],
    original_product_name: str,
    max_days: float,
) -> list[tuple[dict[str, str], float]]:
    fish_day = datetime(fish_time.year, fish_time.month, fish_time.day, tzinfo=timezone.utc)
    search_days = int(max_days) + 2
    products = []
    for delta in range(-search_days, search_days + 1):
        products.extend(products_by_day.get(fish_day + timedelta(days=delta), []))

    candidates = []
    for product in products:
        if product["product_name"] == original_product_name:
            continue
        gap_seconds = (product["start_dt"] - fish_time).total_seconds()
        gap_days_signed = gap_seconds / 86400.0
        gap_days = abs(gap_days_signed)
        if gap_days > max_days:
            continue
        score = (gap_days, 1 if gap_seconds > 0 else 0)
        candidates.append((score, product, gap_days))
    candidates.sort(key=lambda item: item[0])
    return [(product, gap_days) for _, product, gap_days in candidates]


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    target_columns = [short for _, short in TOP_SPECIES]
    fieldnames = [
        "fish_event_id",
        "fish_time",
        "fish_date",
        "fish_lat",
        "fish_lon",
        "gear",
        "product_id",
        "product_name",
        "product_start_utc",
        "product_end_utc",
        "product_time_gap_days",
        "product_before_fish",
    ]
    for col in target_columns:
        fieldnames.extend([col, f"{col}_present", f"{col}_log1p"])
    fieldnames.extend([
        "rescue_reason",
        "rescue_rank",
        "original_product_name",
        "original_product_start_utc",
    ])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-manifest", type=Path, default=ORIGINAL_MANIFEST)
    parser.add_argument("--training-table", type=Path, default=TRAINING_TABLE)
    parser.add_argument("--fwc-csv", type=Path, default=FWC_FIM_CSV)
    parser.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--valid-column", default="valid_fraction_5x5")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--max-days", type=float, default=14.0)
    parser.add_argument("--candidates-per-event", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    main()
