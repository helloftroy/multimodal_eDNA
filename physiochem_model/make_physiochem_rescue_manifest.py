#!/usr/bin/env python3
"""Make an alternate-product manifest for low-quality/missing physiochem rows.

The first physiochem pass chooses the closest OLCI product in time for each
sample. This script identifies samples that either:
  * never appeared in the extracted training table, or
  * have a center pixel below a valid-fraction threshold

It then searches the Sentinel-3 catalogue for the next closest OLCI products,
excluding the product already tried. The output manifest can be passed directly
to run_physiochem_feature_pipeline.py with a separate output table.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

from make_physiochem_manifest import CATALOGUE_CSV, DATA_DIR, TARGET_COLUMNS, load_olci_products, parse_utc


ORIGINAL_MANIFEST = DATA_DIR / "physiochem_olci_manifest.csv"
TRAINING_TABLE = DATA_DIR / "physiochem_training_table.csv"
OUT_CSV = DATA_DIR / "physiochem_rescue_olci_manifest.csv"


def main() -> None:
    args = parse_args()
    original_rows = load_rows(args.original_manifest)
    training_rows = load_rows(args.training_table)
    products = load_olci_products(args.catalogue_csv)

    needs_rescue = identify_samples_to_rescue(original_rows, training_rows, args.valid_column, args.min_valid_fraction)
    rescue_rows = build_rescue_manifest(
        original_rows,
        products,
        needs_rescue,
        args.max_days,
        args.candidates_per_sample,
    )
    write_manifest(rescue_rows, args.out_csv)

    by_reason = {}
    for reason in needs_rescue.values():
        by_reason[reason] = by_reason.get(reason, 0) + 1
    unique_products = {row["product_id"] for row in rescue_rows}
    sample_ids_with_candidate = {row["sample_id"] for row in rescue_rows}

    print(f"Original manifest rows: {len(original_rows):,}")
    print(f"Extracted training rows: {len(training_rows):,}")
    print(f"Samples needing rescue: {len(needs_rescue):,}")
    for reason, count in sorted(by_reason.items()):
        print(f"  {reason}: {count:,}")
    print(f"Samples with at least one rescue candidate: {len(sample_ids_with_candidate):,}")
    print(f"Rescue manifest rows: {len(rescue_rows):,}")
    print(f"Unique alternate OLCI products: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def identify_samples_to_rescue(
    original_rows: list[dict[str, str]],
    training_rows: list[dict[str, str]],
    valid_column: str,
    min_valid_fraction: float,
) -> dict[str, str]:
    manifest_ids = {row["sample_id"] for row in original_rows}
    training_by_sample = {row["sample_id"]: row for row in training_rows if row.get("sample_id")}

    needs_rescue = {}
    for sample_id in sorted(manifest_ids - set(training_by_sample)):
        needs_rescue[sample_id] = "not_extracted"

    for sample_id, row in training_by_sample.items():
        try:
            valid_fraction = float(row.get(valid_column, "0") or 0)
        except ValueError:
            valid_fraction = 0.0
        if valid_fraction < min_valid_fraction:
            needs_rescue[sample_id] = f"{valid_column}_lt_{min_valid_fraction:g}"
    return needs_rescue


def build_rescue_manifest(
    original_rows: list[dict[str, str]],
    products: list[dict[str, str]],
    needs_rescue: dict[str, str],
    max_days: float,
    candidates_per_sample: int,
) -> list[dict[str, str]]:
    original_by_sample = {row["sample_id"]: row for row in original_rows}
    rescue_rows = []
    for sample_id, reason in needs_rescue.items():
        original = original_by_sample.get(sample_id)
        if original is None:
            continue
        sample_time = parse_utc(original["sample_time"])
        candidates = ranked_candidate_products(sample_time, products, original["product_name"], max_days)
        for rank, (product, gap_days) in enumerate(candidates[:candidates_per_sample], start=1):
            row = dict(original)
            row.update({
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "product_start_utc": product["start_utc"],
                "product_end_utc": product["end_utc"],
                "product_time_gap_days": f"{gap_days:.4f}",
                "product_before_sample": "yes" if product["start_dt"] <= sample_time else "no",
                "rescue_reason": reason,
                "rescue_rank": str(rank),
                "original_product_name": original["product_name"],
                "original_product_start_utc": original["product_start_utc"],
            })
            rescue_rows.append(row)
    return rescue_rows


def ranked_candidate_products(
    sample_time: datetime,
    products: list[dict[str, str]],
    original_product_name: str,
    max_days: float,
) -> list[tuple[dict[str, str], float]]:
    candidates = []
    for product in products:
        if product["product_name"] == original_product_name:
            continue
        gap_seconds = (product["start_dt"] - sample_time).total_seconds()
        gap_days_signed = gap_seconds / 86400.0
        gap_days = abs(gap_days_signed)
        if gap_days > max_days:
            continue
        # Prefer closest in time, then a product before the sample if tied.
        score = (gap_days, 1 if gap_seconds > 0 else 0)
        candidates.append((score, product, gap_days))
    candidates.sort(key=lambda item: item[0])
    return [(product, gap_days) for _, product, gap_days in candidates]


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "sample_time",
        "sample_date",
        "lat",
        "lon",
        "depth",
        "depth_class",
        "cruise_id",
        "product_id",
        "product_name",
        "product_start_utc",
        "product_end_utc",
        "product_time_gap_days",
        "product_before_sample",
    ] + TARGET_COLUMNS + [
        "rescue_reason",
        "rescue_rank",
        "original_product_name",
        "original_product_start_utc",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-manifest", type=Path, default=ORIGINAL_MANIFEST)
    parser.add_argument("--training-table", type=Path, default=TRAINING_TABLE)
    parser.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--valid-column", default="valid_fraction_1x1")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--max-days", type=float, default=14.0)
    parser.add_argument("--candidates-per-sample", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    main()
