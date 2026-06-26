#!/usr/bin/env python3
"""Build an eDNA ecology manifest matched to Granite satellite tiles.

The output is the Stage 1 training table for satellite-to-ecology models:
one eDNA sample group per row, a matched Granite-ready tile path, basis-style
metadata columns compatible with the fish Granite scripts, physiochemical
targets when available, and eDNA PC targets.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LATENT_ROOTS = [
    SCRIPT_DIR,
    PROJECT_DIR / "eDNA_data_sources" / "processed" / "latent_spaces",
    PROJECT_DIR / "eDNA" / "processed" / "latent_spaces",
    REPO_DIR / "eDNA" / "processed" / "latent_spaces",
]
DEFAULT_OUT = REPO_DIR / "eDNA_processing" / "edna_granite_ecology_manifest.csv"
DEFAULT_TILES_DIRS = [
    REPO_DIR / "satellite" / "granite_data" / "tiles",
    REPO_DIR / "satellite" / "granite_data" / "tiles 2",
    REPO_DIR / "satellite" / "granite_data" / "tiles 3",
    REPO_DIR / "satellite" / "granite_data" / "tiles 4",
]
PHYS_TARGETS = [
    "phys_temp",
    "phys_sal",
    "phys_o2_ctd",
    "phys_nh4",
    "phys_po4",
    "phys_no3_no2",
    "phys_no3",
    "phys_no2",
    "phys_si",
    "phys_chl",
    "phys_pheo",
]
PC_TARGETS = [f"PC{i}" for i in range(1, 21)]
NMF_TARGETS = [f"NMF{i}" for i in range(1, 41)]


@dataclass(frozen=True)
class Tile:
    path: Path
    date: datetime
    lat: float
    lon: float


@dataclass(frozen=True)
class EdnaEvent:
    row: dict[str, str]
    event_id: str
    time: datetime
    lat: float
    lon: float


def main() -> None:
    args = parse_args()
    score_csv = args.edna_scores or default_scores_path(args.assay, args.transform)
    events = load_edna_events(score_csv, args)
    if not events:
        raise SystemExit(f"No usable eDNA rows found in {score_csv}")

    tile_dirs = args.tiles_dir or [path for path in DEFAULT_TILES_DIRS if path.exists()]
    tiles = load_tiles(tile_dirs, progress_every=args.tile_progress_every)
    if not tiles:
        raise SystemExit(f"No readable .npz tiles found under: {', '.join(str(path) for path in tile_dirs)}")

    rows = match_events_to_tiles(events, index_tiles_by_day(tiles), args.max_days, args.max_km, args)
    if not rows:
        raise SystemExit("No eDNA rows matched to Granite tiles. Try larger --max-days or --max-km.")

    write_csv(args.out_csv, rows)
    summarize(rows, events, tiles, args.out_csv)


def default_scores_path(assay: str, transform: str) -> Path:
    filename = f"{assay}_{transform}_pca_scores.csv"
    for root in DEFAULT_LATENT_ROOTS:
        candidate = root / filename
        if candidate.exists():
            return candidate
    return DEFAULT_LATENT_ROOTS[0] / filename


def load_edna_events(path: Path, args: argparse.Namespace) -> list[EdnaEvent]:
    rows = read_csv(path)
    rows = merge_extra_score_tables(rows, args.extra_scores)
    events = []
    for row in rows:
        try:
            event_time = parse_utc(row[args.time_column])
            lat = float(row[args.lat_column])
            lon = float(row[args.lon_column])
        except (KeyError, ValueError):
            continue
        event_id = row.get("group_id") or row.get("keyfield") or f"{event_time:%Y%m%dT%H%M%S}_{lat:.5f}_{lon:.5f}"
        events.append(EdnaEvent(row=row, event_id=event_id, time=event_time, lat=lat, lon=lon))
    return events


def merge_extra_score_tables(rows: list[dict[str, str]], extra_paths: list[Path] | None) -> list[dict[str, str]]:
    if not extra_paths:
        return rows
    merged = [dict(row) for row in rows]
    row_by_group = {row.get("group_id", ""): row for row in merged if row.get("group_id", "")}
    for path in extra_paths:
        extra_rows = read_csv(path)
        if not extra_rows:
            continue
        copied = 0
        value_cols = [col for col in extra_rows[0] if col != "group_id"]
        for extra in extra_rows:
            group_id = extra.get("group_id", "")
            target = row_by_group.get(group_id)
            if target is None:
                continue
            for col in value_cols:
                target[col] = extra.get(col, "")
            copied += 1
        print(f"Merged extra score table: {path} rows_matched={copied:,} columns={', '.join(value_cols)}", flush=True)
    return merged


def load_tiles(tile_dirs: list[Path], progress_every: int) -> list[Tile]:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("numpy is required to read Granite tile metadata.") from exc

    tiles: list[Tile] = []
    for tile_dir in tile_dirs:
        scanned = 0
        loaded_before = len(tiles)
        print(f"Scanning tiles under: {tile_dir}", flush=True)
        for path in tile_dir.rglob("*.npz"):
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                print(f"  scanned {scanned:,}; loaded {len(tiles) - loaded_before:,}", flush=True)
            try:
                with np.load(path, allow_pickle=False) as z:
                    date = scalar_to_str(z["date"])
                    lat = float(z["lat_center"])
                    lon = float(z["lon_center"])
            except Exception as exc:
                print(f"Skipping unreadable tile {path}: {exc}", flush=True)
                continue
            if math.isfinite(lat) and math.isfinite(lon):
                tiles.append(Tile(path=path, date=parse_utc(date), lat=lat, lon=lon))
        print(f"  finished {tile_dir}: scanned {scanned:,}; loaded {len(tiles) - loaded_before:,}", flush=True)
    return tiles


def index_tiles_by_day(tiles: list[Tile]) -> dict[datetime, list[Tile]]:
    out: dict[datetime, list[Tile]] = {}
    for tile in tiles:
        day = datetime(tile.date.year, tile.date.month, tile.date.day, tzinfo=timezone.utc)
        out.setdefault(day, []).append(tile)
    return out


def match_events_to_tiles(
    events: list[EdnaEvent],
    tiles_by_day: dict[datetime, list[Tile]],
    max_days: int,
    max_km: float,
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    rows = []
    for event in events:
        event_day = datetime(event.time.year, event.time.month, event.time.day, tzinfo=timezone.utc)
        candidates = []
        for delta in range(-max_days, max_days + 1):
            candidates.extend(tiles_by_day.get(event_day + timedelta(days=delta), []))

        best_tile = None
        best_gap_days = math.inf
        best_km = math.inf
        for tile in candidates:
            km = haversine_km(event.lat, event.lon, tile.lat, tile.lon)
            if km > max_km:
                continue
            gap_days = abs((tile.date - event.time).total_seconds()) / 86400.0
            score = (gap_days, 1 if tile.date > event.time else 0, km)
            best_score = (best_gap_days, 1 if best_tile and best_tile.date > event.time else 0, best_km)
            if best_tile is None or score < best_score:
                best_tile = tile
                best_gap_days = gap_days
                best_km = km

        if best_tile is None:
            continue

        source = event.row
        row = {
            "tile_path": str(best_tile.path),
            "tile_date": best_tile.date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tile_lat": f"{best_tile.lat:.6f}",
            "tile_lon": f"{best_tile.lon:.6f}",
            "edna_event_id": event.event_id,
            "edna_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "edna_lat": f"{event.lat:.6f}",
            "edna_lon": f"{event.lon:.6f}",
            "fish_event_id": event.event_id,
            "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_lat": f"{event.lat:.6f}",
            "fish_lon": f"{event.lon:.6f}",
            "match_day_gap": f"{best_gap_days:.4f}",
            "match_distance_km": f"{best_km:.4f}",
            "assay": args.assay,
            "transform": args.transform,
        }
        for col in [
            "group_id",
            "keyfield",
            "eventDateZulu",
            "materialSampleID",
            "cruise_id",
            "expedition_id",
            "line_id",
            "line_name",
            "station",
            "depth_category",
            "minimumDepthInMeters",
            "maximumDepthInMeters",
            "tot_depth_water_col",
            "replicate_count",
            "sample_names",
            "physiochem_matched",
            "distance_to_shore_km",
            "ocean_depth_m",
            "log10_ocean_depth_m",
        ]:
            if col in source:
                row[col] = source.get(col, "")
        for col in PHYS_TARGETS + PC_TARGETS + NMF_TARGETS:
            if col in source:
                row[col] = source.get(col, "")
        rows.append(row)
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(col for row in rows for col in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]], events: list[EdnaEvent], tiles: list[Tile], out_csv: Path) -> None:
    print(f"eDNA events loaded: {len(events):,}", flush=True)
    print(f"Granite tiles loaded: {len(tiles):,}", flush=True)
    print(f"Matched rows: {len(rows):,}", flush=True)
    print(f"Wrote manifest: {out_csv}", flush=True)
    if rows:
        gaps = [float(row["match_day_gap"]) for row in rows]
        kms = [float(row["match_distance_km"]) for row in rows]
        print(
            "Match gap days min/median/max: "
            f"{min(gaps):.3f}/{median(gaps):.3f}/{max(gaps):.3f}",
            flush=True,
        )
        print(
            "Match distance km min/median/max: "
            f"{min(kms):.3f}/{median(kms):.3f}/{max(kms):.3f}",
            flush=True,
        )


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return radius_km * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def scalar_to_str(value) -> str:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay", choices=["16s", "18s"], default="16s")
    parser.add_argument("--transform", choices=["hellinger", "clr"], default="hellinger")
    parser.add_argument("--edna-scores", type=Path, help="Optional explicit eDNA PCA score table.")
    parser.add_argument("--extra-scores", type=Path, action="append", help="Optional extra score table(s), joined by group_id, e.g. NMF scores.")
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tiles-dir", type=Path, action="append", help="Repeatable Granite tile directory. Defaults to satellite/granite_data/tiles*.")
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--max-km", type=float, default=20.0)
    parser.add_argument("--time-column", default="eventDateZulu")
    parser.add_argument("--lat-column", default="lat")
    parser.add_argument("--lon-column", default="lon")
    parser.add_argument("--tile-progress-every", type=int, default=100000)
    return parser.parse_args()


if __name__ == "__main__":
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    main()
