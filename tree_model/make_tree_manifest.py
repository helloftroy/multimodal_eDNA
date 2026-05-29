#!/usr/bin/env python3
"""Create a fish-event-to-OLCI manifest for tree-model baselines.

Each output row is one CRCP station/date event with top-3 fish abundance labels
and the nearest Sentinel-3 OLCI product by time. Products are chosen from the
existing satellite/granite_data/catalogue.csv. Spatial matching to the exact
fish lat/lon happens later during feature extraction, after the .zip is opened.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
CRCP_CSV = REPO_DIR / "fish" / "CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv"
CATALOGUE_CSV = REPO_DIR / "satellite" / "granite_data" / "catalogue.csv"
OUT_CSV = Path(__file__).resolve().parent / "tree_fish_olci_manifest.csv"

TOP_SPECIES = [
    ("Coryphopterus personatus", "masked_goby"),
    ("Thalassoma bifasciatum", "bluehead"),
    ("Stegastes partitus", "bicolor_damselfish"),
]


@dataclass
class FishEvent:
    event_id: str
    time: datetime
    lat: float
    lon: float
    targets: dict[str, float]
    region: str
    sub_region: str


def main() -> None:
    args = parse_args()
    fish_events = load_fish_events(args.crcp_csv)
    products = load_olci_products(args.catalogue_csv)
    rows = build_manifest(fish_events, products, args.max_days)
    write_manifest(rows, args.out_csv)

    unique_products = {row["product_id"] for row in rows}
    print(f"CRCP fish events: {len(fish_events):,}")
    print(f"OLCI products in catalogue: {len(products):,}")
    print(f"Matched fish events: {len(rows):,}")
    print(f"Unique OLCI downloads needed: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_fish_events(path: Path) -> list[FishEvent]:
    species_names = {name for name, _ in TOP_SPECIES}
    by_key: dict[tuple[str, str, str, str, str], FishEvent] = {}

    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("time") == "UTC" or row.get("latitude") == "degrees_north":
                continue
            try:
                event_time = parse_utc(row["time"])
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                num = float(row["NUM"] or 0.0)
            except ValueError:
                continue

            key = (
                row["time"],
                f"{lat:.6f}",
                f"{lon:.6f}",
                row["PRIMARY_SAMPLE_UNIT"],
                row["STATION_NR"],
            )
            event = by_key.get(key)
            if event is None:
                event_id = f"{row['PRIMARY_SAMPLE_UNIT']}_{row['STATION_NR']}_{event_time.strftime('%Y%m%d')}"
                event = FishEvent(
                    event_id=event_id,
                    time=event_time,
                    lat=lat,
                    lon=lon,
                    targets={short: 0.0 for _, short in TOP_SPECIES},
                    region=row["REGION_DESCRIPTION"] or row["REGION"],
                    sub_region=row["SUB_REGION_NAME"],
                )
                by_key[key] = event

            sci_name = row["SCIENTIFIC_NAME"].strip()
            if sci_name in species_names:
                short = next(short for name, short in TOP_SPECIES if name == sci_name)
                event.targets[short] += num

    return sorted(by_key.values(), key=lambda event: event.time)


def load_olci_products(path: Path) -> list[dict[str, str]]:
    products = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["product_type"] != "OL_2_WFR":
                continue
            row = dict(row)
            row["start_dt"] = parse_utc(row["start_utc"])
            products.append(row)
    return sorted(products, key=lambda row: row["start_dt"])


def build_manifest(
    fish_events: list[FishEvent],
    products: list[dict[str, str]],
    max_days: float,
) -> list[dict[str, str]]:
    target_columns = [short for _, short in TOP_SPECIES]
    rows = []

    for event in fish_events:
        product, gap_days = closest_product(event.time, products, max_days)
        if product is None:
            continue

        row = {
            "fish_event_id": event.event_id,
            "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_date": event.time.date().isoformat(),
            "fish_lat": f"{event.lat:.6f}",
            "fish_lon": f"{event.lon:.6f}",
            "region": event.region,
            "sub_region": event.sub_region,
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "product_start_utc": product["start_utc"],
            "product_end_utc": product["end_utc"],
            "product_time_gap_days": f"{gap_days:.4f}",
            "product_before_fish": "yes" if product["start_dt"] <= event.time else "no",
        }
        for col in target_columns:
            row[col] = f"{event.targets[col]:.6g}"
        rows.append(row)

    return rows


def closest_product(
    event_time: datetime,
    products: list[dict[str, str]],
    max_days: float,
) -> tuple[dict[str, str] | None, float]:
    best = None
    best_score = None
    for product in products:
        gap_seconds = (product["start_dt"] - event_time).total_seconds()
        gap_days = gap_seconds / 86400.0
        abs_gap_days = abs(gap_days)
        if abs_gap_days > max_days:
            continue
        # Primary sort: closest time. Tie-break: prefer product before fish event.
        score = (abs_gap_days, 1 if gap_seconds > 0 else 0)
        if best_score is None or score < best_score:
            best = product
            best_score = score
    if best is None:
        return None, 0.0
    return best, abs((best["start_dt"] - event_time).total_seconds()) / 86400.0


def write_manifest(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "fish_event_id",
        "fish_time",
        "fish_date",
        "fish_lat",
        "fish_lon",
        "region",
        "sub_region",
        "product_id",
        "product_name",
        "product_start_utc",
        "product_end_utc",
        "product_time_gap_days",
        "product_before_fish",
        "masked_goby",
        "bluehead",
        "bicolor_damselfish",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crcp-csv", type=Path, default=CRCP_CSV)
    parser.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--max-days", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()
