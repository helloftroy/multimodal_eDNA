#!/usr/bin/env python3
"""Build an FWC FIM fish-label manifest for Granite satellite tiles."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


FWC_CSV = Path(__file__).resolve().parent / "fwc_fim_2016_onward.csv"
TILES_DIR = Path(__file__).resolve().parents[1] / "satellite" / "granite_data" / "tiles"
OUT_CSV = Path(__file__).resolve().parent / "fwc_fim_top3_fish_tile_manifest.csv"

TOP_SPECIES = [
    ("Eucinostomus spp.", "eucinostomus"),
    ("Lagodon rhomboides", "pinfish"),
    ("Callinectes sapidus", "blue_crab"),
]


@dataclass(frozen=True)
class Tile:
    path: Path
    date: datetime
    lat: float
    lon: float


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
    tiles = load_tiles(args.tiles_dir)
    fish_events = load_fwc_events(args.fwc_csv)

    if not tiles:
        raise SystemExit(f"No .npz tiles found under {args.tiles_dir}")
    if not fish_events:
        raise SystemExit(f"No FWC FIM fish events found in {args.fwc_csv}")

    rows = match_events_to_tiles(
        fish_events,
        index_tiles_by_day(tiles),
        max_days=args.max_days,
        max_km=args.max_km,
    )
    write_manifest(rows, args.out_csv)

    print(f"Tiles loaded: {len(tiles):,}")
    print(f"FWC FIM events loaded: {len(fish_events):,}")
    print(f"Matched events: {len(rows):,}")
    print(f"Wrote: {args.out_csv}")


def load_tiles(tile_dir: Path) -> list[Tile]:
    tiles = []
    for path in sorted(tile_dir.rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as z:
                date = scalar_to_str(z["date"])
                lat = float(z["lat_center"])
                lon = float(z["lon_center"])
        except Exception as exc:
            print(f"Skipping unreadable tile {path}: {exc}")
            continue
        if math.isfinite(lat) and math.isfinite(lon):
            tiles.append(Tile(path=path, date=parse_utc(date), lat=lat, lon=lon))
    return tiles


def load_fwc_events(path: Path) -> list[FishEvent]:
    species_names = {name for name, _ in TOP_SPECIES}
    by_ref: dict[str, FishEvent] = {}

    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                event_time = datetime.fromisoformat(row["Sampling_Date_UTC"]).replace(tzinfo=timezone.utc)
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

    return list(by_ref.values())


def index_tiles_by_day(tiles: list[Tile]) -> dict[datetime, list[Tile]]:
    by_day = defaultdict(list)
    for tile in tiles:
        day = datetime(tile.date.year, tile.date.month, tile.date.day, tzinfo=timezone.utc)
        by_day[day].append(tile)
    return by_day


def match_events_to_tiles(
    events: list[FishEvent],
    tiles_by_day: dict[datetime, list[Tile]],
    max_days: int,
    max_km: float,
) -> list[dict[str, str]]:
    rows = []
    target_columns = [short for _, short in TOP_SPECIES]

    for event in events:
        event_day = datetime(event.time.year, event.time.month, event.time.day, tzinfo=timezone.utc)
        candidates = []
        for delta in range(-max_days, max_days + 1):
            candidates.extend(tiles_by_day.get(event_day + timedelta(days=delta), []))

        best_tile = None
        best_score = None
        for tile in candidates:
            km = haversine_km(event.lat, event.lon, tile.lat, tile.lon)
            if km > max_km:
                continue
            gap_days = abs((tile.date - event.time).total_seconds()) / 86400.0
            # Tie-break toward the tile before the fish sample time.
            score = (gap_days, 1 if tile.date > event.time else 0, km)
            if best_score is None or score < best_score:
                best_tile = tile
                best_score = score

        if best_tile is None or best_score is None:
            continue

        row = {
            "tile_path": str(best_tile.path),
            "tile_date": best_tile.date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tile_lat": f"{best_tile.lat:.6f}",
            "tile_lon": f"{best_tile.lon:.6f}",
            "fish_event_id": event.event_id,
            "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_lat": f"{event.lat:.6f}",
            "fish_lon": f"{event.lon:.6f}",
            "gear": event.gear,
            "match_day_gap": f"{best_score[0]:.4f}",
            "match_distance_km": f"{best_score[1]:.4f}",
        }
        for col in target_columns:
            row[col] = f"{event.targets[col]:.6g}"
            row[f"{col}_present"] = "1" if event.targets[col] > 0 else "0"
        rows.append(row)

    return rows


def write_manifest(rows: list[dict[str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tile_path",
        "tile_date",
        "tile_lat",
        "tile_lon",
        "fish_event_id",
        "fish_time",
        "fish_lat",
        "fish_lon",
        "gear",
        "match_day_gap",
        "match_distance_km",
        "eucinostomus",
        "eucinostomus_present",
        "pinfish",
        "pinfish_present",
        "blue_crab",
        "blue_crab_present",
    ]
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def scalar_to_str(value: np.ndarray) -> str:
    raw = value.item()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fwc-csv", type=Path, default=FWC_CSV)
    parser.add_argument("--tiles-dir", type=Path, default=TILES_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--max-km", type=float, default=15.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()
