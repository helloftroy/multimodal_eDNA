#!/usr/bin/env python3
"""Pair each OLCI product with the closest SLSTR/SST product before download.

Reads granite_data/catalogue.csv and rewrites it with extra pairing columns:
  download          yes/no
  pair_role         olci / paired_sst / unpaired_sst
  paired_product_id product_id of the paired product
  pair_time_gap_min distance from OLCI start to SST time interval in minutes
  pair_satellite_relation same_satellite / cross_satellite

Only OLCI products and their selected paired SST products are marked download=yes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CATALOGUE_CSV = BASE_DIR / "granite_data" / "catalogue.csv"

# Same-satellite OLCI/SST passes should overlap or be close in time. A gap of 0
# means the OLCI start time falls inside the SST product's start/end interval.
MAX_PAIR_GAP_MINUTES = 180


def main() -> None:
    args = parse_args()
    rows = read_catalogue()
    if args.fill_unpaired_only:
        fill_unpaired_cross_satellite(rows)
        return

    pair_all_products(rows)


def pair_all_products(rows: list[dict[str, str]]) -> None:
    olci_rows = [r for r in rows if r["product_type"] == "OL_2_WFR"]
    sst_rows = [r for r in rows if r["product_type"] == "SL_2_WST"]

    for row in rows:
        row["download"] = "no"
        row["pair_role"] = ""
        row["paired_product_id"] = ""
        row["paired_product_name"] = ""
        row["pair_time_gap_min"] = ""
        row["pair_satellite_relation"] = ""

    sst_by_id = {r["product_id"]: r for r in sst_rows}
    paired_sst_ids: set[str] = set()
    olci_with_pair = 0

    for olci in olci_rows:
        pair, gap_min = closest_sst_pair(olci, sst_rows, allow_cross_satellite_fallback=True)
        olci["download"] = "yes"
        olci["pair_role"] = "olci"

        if pair is None:
            continue

        olci_with_pair += 1
        paired_sst_ids.add(pair["product_id"])
        olci["paired_product_id"] = pair["product_id"]
        olci["paired_product_name"] = pair["product_name"]
        olci["pair_time_gap_min"] = f"{gap_min:.3f}"
        olci["pair_satellite_relation"] = satellite_relation(olci, pair)

    for sst_id in paired_sst_ids:
        sst = sst_by_id[sst_id]
        sst["download"] = "yes"
        sst["pair_role"] = "paired_sst"

    for sst in sst_rows:
        if sst["product_id"] not in paired_sst_ids:
            sst["pair_role"] = "unpaired_sst"

    write_catalogue(rows)

    print(f"OLCI products: {len(olci_rows)}")
    print(f"SST products: {len(sst_rows)}")
    print(f"OLCI products with SST pair: {olci_with_pair}")
    print(f"unique paired SST products: {len(paired_sst_ids)}")
    print(f"download=yes rows: {sum(1 for r in rows if r['download'] == 'yes')}")
    print(f"updated {CATALOGUE_CSV}")


def fill_unpaired_cross_satellite(rows: list[dict[str, str]]) -> None:
    olci_rows = [r for r in rows if r["product_type"] == "OL_2_WFR"]
    sst_rows = [r for r in rows if r["product_type"] == "SL_2_WST"]
    sst_by_id = {r["product_id"]: r for r in sst_rows}
    unpaired_olci = [r for r in olci_rows if not r.get("paired_product_id")]

    filled = 0
    for olci in unpaired_olci:
        pair, gap_min = closest_sst_pair(olci, sst_rows, allow_cross_satellite_fallback=True)
        if pair is None:
            continue
        olci["download"] = "yes"
        olci["pair_role"] = "olci"
        olci["paired_product_id"] = pair["product_id"]
        olci["paired_product_name"] = pair["product_name"]
        olci["pair_time_gap_min"] = f"{gap_min:.3f}"
        olci["pair_satellite_relation"] = satellite_relation(olci, pair)
        filled += 1

    for olci in olci_rows:
        if olci.get("paired_product_id") and not olci.get("pair_satellite_relation"):
            pair = sst_by_id.get(olci["paired_product_id"])
            if pair is not None:
                olci["pair_satellite_relation"] = satellite_relation(olci, pair)

    paired_sst_ids = {r["paired_product_id"] for r in olci_rows if r.get("paired_product_id")}
    for sst in sst_rows:
        if sst["product_id"] in paired_sst_ids:
            sst["download"] = "yes"
            sst["pair_role"] = "paired_sst"
        else:
            sst["download"] = "no"
            sst["pair_role"] = "unpaired_sst"

    write_catalogue(rows)

    print(f"previously unpaired OLCI products: {len(unpaired_olci)}")
    print(f"filled with cross/same fallback: {filled}")
    print(f"still unpaired: {len(unpaired_olci) - filled}")
    print(f"download=yes rows: {sum(1 for r in rows if r['download'] == 'yes')}")
    print(f"updated {CATALOGUE_CSV}")


def closest_sst_pair(
    olci: dict[str, str],
    sst_rows: list[dict[str, str]],
    allow_cross_satellite_fallback: bool,
) -> tuple[dict[str, str] | None, float]:
    pair, gap_min = closest_sst_pair_from_candidates(
        olci,
        [sst for sst in sst_rows if sst["satellite"] == olci["satellite"]],
    )
    if pair is not None and gap_min <= MAX_PAIR_GAP_MINUTES:
        return pair, gap_min

    if allow_cross_satellite_fallback:
        pair, gap_min = closest_sst_pair_from_candidates(
            olci,
            [sst for sst in sst_rows if sst["satellite"] != olci["satellite"]],
        )
        if pair is not None and gap_min <= MAX_PAIR_GAP_MINUTES:
            return pair, gap_min

    return None, gap_min


def closest_sst_pair_from_candidates(
    olci: dict[str, str],
    sst_rows: list[dict[str, str]],
) -> tuple[dict[str, str] | None, float]:
    olci_time = parse_time(olci["start_utc"])
    best = None
    best_gap_min = float("inf")
    best_midpoint_gap_min = float("inf")

    for sst in sst_rows:
        gap_min = interval_gap_minutes(olci_time, parse_time(sst["start_utc"]), parse_time(sst["end_utc"]))
        midpoint_gap_min = midpoint_gap_minutes(olci_time, parse_time(sst["start_utc"]), parse_time(sst["end_utc"]))
        if (gap_min, midpoint_gap_min) < (best_gap_min, best_midpoint_gap_min):
            best = sst
            best_gap_min = gap_min
            best_midpoint_gap_min = midpoint_gap_min

    if best is None or best_gap_min > MAX_PAIR_GAP_MINUTES:
        return None, best_gap_min
    return best, best_gap_min


def satellite_relation(olci: dict[str, str], sst: dict[str, str]) -> str:
    return "same_satellite" if olci["satellite"] == sst["satellite"] else "cross_satellite"


def read_catalogue() -> list[dict[str, str]]:
    with CATALOGUE_CSV.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def write_catalogue(rows: list[dict[str, str]]) -> None:
    fieldnames = list(rows[0].keys())
    for field in [
        "download",
        "pair_role",
        "paired_product_id",
        "paired_product_name",
        "pair_time_gap_min",
        "pair_satellite_relation",
    ]:
        if field not in fieldnames:
            fieldnames.append(field)

    with CATALOGUE_CSV.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def interval_gap_minutes(target: datetime, start: datetime, end: datetime) -> float:
    if start <= target <= end:
        return 0.0
    return min(abs((target - start).total_seconds()), abs((target - end).total_seconds())) / 60


def midpoint_gap_minutes(target: datetime, start: datetime, end: datetime) -> float:
    midpoint = start + (end - start) / 2
    return abs((target - midpoint).total_seconds()) / 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fill-unpaired-only",
        action="store_true",
        help="Only revisit currently unpaired OLCI products and allow cross-satellite SST fallback.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
