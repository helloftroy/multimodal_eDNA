#!/usr/bin/env python3
"""Create an FWC FIM fish-event-to-OLCI manifest for tree-model baselines."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import math


REPO_DIR = Path(__file__).resolve().parents[1]
FWC_FIM_CSV = (
    REPO_DIR / "fish" / "fwc_fim_2016_onward.csv"
    if (REPO_DIR / "fish" / "fwc_fim_2016_onward.csv").exists()
    else REPO_DIR.parent / "fish" / "fwc_fim_2016_onward.csv"
)
CATALOGUE_CSV = REPO_DIR / "satellite" / "granite_data" / "catalogue.csv"
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_CSV = DATA_DIR / "tree_fwc_fim_olci_manifest.csv"

TOP_SPECIES = [
    ("Eucinostomus spp.", "eucinostomus"),
    ("Lagodon rhomboides", "pinfish"),
    ("Callinectes sapidus", "blue_crab"),
    ("Eucinostomus harengulus", "tidewater_mojarra"),
    ("Anchoa mitchilli", "bay_anchovy"),
    ("Eucinostomus gula", "silver_jenny"),
    ("Menidia spp.", "silversides"),
    ("Microgobius gulosus", "clown_goby"),
    ("Farfantepenaeus duorarum", "pink_shrimp"),
    ("Bairdiella chrysoura", "silver_perch"),
]


@dataclass
class FishEvent:
    event_id: str
    time: datetime
    lat: float
    lon: float
    targets: dict[str, float]
    gear: str


def main() -> None:
    args = parse_args()
    fish_events = load_fwc_events(args.fwc_csv)
    products = load_olci_products(args.catalogue_csv)
    rows = build_manifest(fish_events, index_products_by_day(products), args.max_days)
    write_manifest(rows, args.out_csv)

    unique_products = {row["product_id"] for row in rows}
    print(f"FWC FIM events: {len(fish_events):,}")
    print(f"OLCI products in catalogue: {len(products):,}")
    print(f"Matched fish events: {len(rows):,}")
    print(f"Unique OLCI downloads needed: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_fwc_events(path: Path) -> list[FishEvent]:
    species_names = {name for name, _ in TOP_SPECIES}
    by_ref: dict[str, FishEvent] = {}

    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                event_time = parse_fwc_date(row["Sampling_Date_UTC"])
                lat = float(row["Latitude"])
                lon = float(row["Longitude"])
                total = float(row["TotalNum"] or 0.0)
            except ValueError:
                continue

            ref = row["Reference"]
            event = by_ref.get(ref)
            if event is None:
                event = FishEvent(
                    event_id=ref,
                    time=event_time,
                    lat=lat,
                    lon=lon,
                    targets={short: 0.0 for _, short in TOP_SPECIES},
                    gear=row.get("Gear", ""),
                )
                by_ref[ref] = event

            sci_name = row["Scientificname"].strip()
            if sci_name in species_names:
                short = next(short for name, short in TOP_SPECIES if name == sci_name)
                event.targets[short] += total

    return sorted(by_ref.values(), key=lambda event: event.time)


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
    products_by_day: dict[datetime, list[dict[str, str]]],
    max_days: float,
) -> list[dict[str, str]]:
    target_columns = [short for _, short in TOP_SPECIES]
    rows = []

    for event in fish_events:
        product, gap_days = closest_product(event.time, products_by_day, max_days)
        if product is None:
            continue

        row = {
            "fish_event_id": event.event_id,
            "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_date": event.time.date().isoformat(),
            "fish_lat": f"{event.lat:.6f}",
            "fish_lon": f"{event.lon:.6f}",
            "gear": event.gear,
            "product_id": product["product_id"],
            "product_name": product["product_name"],
            "product_start_utc": product["start_utc"],
            "product_end_utc": product["end_utc"],
            "product_time_gap_days": f"{gap_days:.4f}",
            "product_before_fish": "yes" if product["start_dt"] <= event.time else "no",
        }
        for col in target_columns:
            row[col] = f"{event.targets[col]:.6g}"
            row[f"{col}_present"] = "1" if event.targets[col] > 0 else "0"
            row[f"{col}_log1p"] = f"{math.log1p(event.targets[col]):.8g}"
        rows.append(row)

    return rows


def index_products_by_day(products: list[dict[str, str]]) -> dict[datetime, list[dict[str, str]]]:
    by_day = defaultdict(list)
    for product in products:
        dt = product["start_dt"]
        day = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
        by_day[day].append(product)
    return by_day


def closest_product(
    event_time: datetime,
    products_by_day: dict[datetime, list[dict[str, str]]],
    max_days: float,
) -> tuple[dict[str, str] | None, float]:
    best = None
    best_score = None
    event_day = datetime(event_time.year, event_time.month, event_time.day, tzinfo=timezone.utc)
    search_days = int(max_days) + 2
    candidates = []
    for delta in range(-search_days, search_days + 1):
        candidates.extend(products_by_day.get(event_day + timedelta(days=delta), []))

    for product in candidates:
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
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_fwc_date(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fwc-csv", type=Path, default=FWC_FIM_CSV)
    parser.add_argument("--catalogue-csv", type=Path, default=CATALOGUE_CSV)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--max-days", type=float, default=3.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()
