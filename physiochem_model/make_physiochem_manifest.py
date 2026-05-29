#!/usr/bin/env python3
"""Create an SFER physiochem-to-OLCI manifest for tree-model baselines."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
PHYSIOCHEM_CSV = REPO_DIR / "physiochem" / "SFER_physiochem_clean_wide.csv"
CATALOGUE_CSV = REPO_DIR / "satellite" / "granite_data" / "catalogue.csv"
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_CSV = DATA_DIR / "physiochem_olci_manifest.csv"

TARGET_COLUMNS = [
    "temp",
    "sal",
    "o2_ctd",
    "nh4",
    "po4",
    "no3_no2",
    "no3",
    "no2",
    "si",
    "chl",
    "pheo",
]


def main() -> None:
    args = parse_args()
    samples = load_samples(args.physiochem_csv)
    products = index_products_by_day(load_olci_products(args.catalogue_csv))
    rows = build_manifest(samples, products, args.max_days)
    write_manifest(rows, args.out_csv)

    unique_products = {row["product_id"] for row in rows}
    print(f"Physiochem samples: {len(samples):,}")
    print(f"Matched samples: {len(rows):,}")
    print(f"Unique OLCI downloads needed: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_samples(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                row = dict(row)
                row["sample_dt"] = parse_sample_time(row["datetime"])
                float(row["lat_dec"])
                float(row["lon_dec"])
            except ValueError:
                continue
            rows.append(row)
    return sorted(rows, key=lambda row: row["sample_dt"])


def load_olci_products(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["product_type"] != "OL_2_WFR":
                continue
            row = dict(row)
            row["start_dt"] = parse_utc(row["start_utc"])
            rows.append(row)
    return sorted(rows, key=lambda row: row["start_dt"])


def index_products_by_day(products: list[dict[str, str]]) -> dict[datetime, list[dict[str, str]]]:
    by_day = defaultdict(list)
    for product in products:
        dt = product["start_dt"]
        day = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
        by_day[day].append(product)
    return by_day


def build_manifest(
    samples: list[dict[str, str]],
    products_by_day: dict[datetime, list[dict[str, str]]],
    max_days: float,
) -> list[dict[str, str]]:
    rows = []
    for sample in samples:
        product, gap_days = closest_product(sample["sample_dt"], products_by_day, max_days)
        if product is None:
            continue
        row = {
            "sample_id": sample["keyfield"],
            "sample_time": sample["sample_dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sample_date": sample["sample_dt"].date().isoformat(),
            "lat": sample["lat_dec"],
            "lon": sample["lon_dec"],
            "depth": sample["depth"],
            "depth_class": sample["depth_class"],
            "cruise_id": sample["cruise_id"],
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "product_start_utc": product["start_utc"],
            "product_end_utc": product["end_utc"],
            "product_time_gap_days": f"{gap_days:.4f}",
            "product_before_sample": "yes" if product["start_dt"] <= sample["sample_dt"] else "no",
        }
        for col in TARGET_COLUMNS:
            row[col] = "" if sample.get(col, "NA") == "NA" else sample.get(col, "")
        rows.append(row)
    return rows


def closest_product(
    sample_time: datetime,
    products_by_day: dict[datetime, list[dict[str, str]]],
    max_days: float,
) -> tuple[dict[str, str] | None, float]:
    best = None
    best_score = None
    sample_day = datetime(sample_time.year, sample_time.month, sample_time.day, tzinfo=timezone.utc)
    search_days = int(max_days) + 2
    candidates = []
    for delta in range(-search_days, search_days + 1):
        candidates.extend(products_by_day.get(sample_day + timedelta(days=delta), []))

    for product in candidates:
        gap_seconds = (product["start_dt"] - sample_time).total_seconds()
        gap_days = gap_seconds / 86400.0
        abs_gap_days = abs(gap_days)
        if abs_gap_days > max_days:
            continue
        score = (abs_gap_days, 1 if gap_seconds > 0 else 0)
        if best_score is None or score < best_score:
            best = product
            best_score = score
    if best is None:
        return None, 0.0
    return best, abs((best["start_dt"] - sample_time).total_seconds()) / 86400.0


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
    ] + TARGET_COLUMNS
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_sample_time(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physiochem-csv", type=Path, default=PHYSIOCHEM_CSV)
    parser.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--max-days", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()
