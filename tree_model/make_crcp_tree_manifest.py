#!/usr/bin/env python3
"""Create a CRCP reef-fish-event-to-OLCI manifest for tree baselines."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from make_tree_manifest import CATALOGUE_CSV, load_olci_products


REPO_DIR = Path(__file__).resolve().parents[1]
CRCP_CSV = (
    REPO_DIR / "fish" / "CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv"
    if (REPO_DIR / "fish" / "CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv").exists()
    else REPO_DIR.parent / "fish" / "CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv"
)
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_CSV = DATA_DIR / "crcp_tree_olci_manifest.csv"

TOP_SPECIES = [
    ("Coryphopterus personatus", "masked_goby"),
    ("Thalassoma bifasciatum", "bluehead"),
    ("Stegastes partitus", "bicolor_damselfish"),
    ("Haemulon aurolineatum", "tomtate"),
    ("Haemulon sp.", "grunt_species"),
    ("Ocyurus chrysurus", "yellowtail_snapper"),
    ("Scarus iseri", "striped_parrotfish"),
    ("Halichoeres bivittatus", "slippery_dick"),
    ("Chromis scotti", "purple_reeffish"),
    ("Haemulon plumierii", "white_grunt"),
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
    fish_events = load_crcp_events(args.crcp_csv)
    products = load_olci_products(args.catalogue_csv)
    rows = build_manifest(fish_events, index_products_by_day(products), args.max_days)
    write_manifest(rows, args.out_csv)

    unique_products = {row["product_id"] for row in rows}
    zero_all = sum(
        all(float(row[short]) == 0 for _, short in TOP_SPECIES)
        for row in rows
    )
    print(f"CRCP events: {len(fish_events):,}")
    print(f"OLCI products in catalogue: {len(products):,}")
    print(f"Matched CRCP events: {len(rows):,}")
    print(f"Rows with all top-10 targets zero: {zero_all:,}")
    print(f"Unique OLCI downloads needed: {len(unique_products):,}")
    print(f"Wrote: {args.out_csv}")


def load_crcp_events(path: Path) -> list[FishEvent]:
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
                total = float(row.get("NUM") or 0.0)
            except ValueError:
                continue

            key = (
                row["time"],
                f"{lat:.6f}",
                f"{lon:.6f}",
                row.get("PRIMARY_SAMPLE_UNIT", ""),
                row.get("STATION_NR", ""),
            )
            event = by_key.get(key)
            if event is None:
                event_id = (
                    f"CRCP_{row.get('PRIMARY_SAMPLE_UNIT', 'NA')}"
                    f"_{row.get('STATION_NR', 'NA')}"
                    f"_{event_time.strftime('%Y%m%d')}"
                )
                event = FishEvent(
                    event_id=event_id,
                    time=event_time,
                    lat=lat,
                    lon=lon,
                    targets={short: 0.0 for _, short in TOP_SPECIES},
                    gear=row.get("HABITAT_TYPE", ""),
                )
                by_key[key] = event

            sci_name = row.get("SCIENTIFIC_NAME", "").strip()
            if sci_name in species_names:
                short = next(short for name, short in TOP_SPECIES if name == sci_name)
                event.targets[short] += total

    return sorted(by_key.values(), key=lambda event: event.time)


def build_manifest(
    fish_events: list[FishEvent],
    products_by_day: dict[datetime, list[dict[str, str]]],
    max_days: float,
) -> list[dict[str, str]]:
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
        for _, short in TOP_SPECIES:
            row[short] = f"{event.targets[short]:.6g}"
            row[f"{short}_present"] = "1" if event.targets[short] > 0 else "0"
            row[f"{short}_log1p"] = f"{math.log1p(event.targets[short]):.8g}"
        rows.append(row)

    return rows


def index_products_by_day(products: list[dict[str, str]]) -> dict[datetime, list[dict[str, str]]]:
    by_day = defaultdict(list)
    for product in products:
        dt = product["start_dt"]
        day = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
        by_day[day].append(product)
    return dict(by_day)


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
        "gear",
        "product_id",
        "product_name",
        "product_start_utc",
        "product_end_utc",
        "product_time_gap_days",
        "product_before_fish",
    ]
    for _, short in TOP_SPECIES:
        fieldnames.extend([short, f"{short}_present", f"{short}_log1p"])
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
