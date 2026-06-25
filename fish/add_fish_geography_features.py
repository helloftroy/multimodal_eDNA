#!/usr/bin/env python3
"""Add fish distance-to-shore and bathymetry metadata to fish CSV tables.

By default this updates the three Granite fish manifests in place:
  gf_maxn_top10_granite_manifest.csv
  fwc_fim_top10_granite_manifest.csv
  crcp_top10_granite_manifest.csv

Columns added:
  distance_to_shore_km
  log10_distance_to_shore_km
  ocean_depth_m
  log10_ocean_depth_m
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


REPO_DIR = Path(__file__).resolve().parents[1]
FISH_DIR = Path(__file__).resolve().parent
DEFAULT_GEOJSON = REPO_DIR / "Florida_Shoreline_1to12000_Scale_Polygon.geojson"
DEFAULT_CRM_FILES = [
    REPO_DIR / "crm_vol3_2023.nc",
    REPO_DIR / "crm_vol4_2023.nc",
]
DEFAULT_TABLES = [
    FISH_DIR / "gf_maxn_top10_granite_manifest.csv",
    FISH_DIR / "fwc_fim_top10_granite_manifest.csv",
    FISH_DIR / "crcp_top10_granite_manifest.csv",
    FISH_DIR / "fwc_fim_top3_granite_manifest.csv",
    FISH_DIR / "crcp_top3_granite_manifest.csv",
]


def main() -> None:
    args = parse_args()
    tables = args.table or DEFAULT_TABLES
    existing = [path for path in tables if path.exists()]
    missing = [path for path in tables if not path.exists()]
    for path in missing:
        print(f"Skipping missing table: {path}", flush=True)
    if not existing:
        raise SystemExit("No input tables found.")

    table_rows = [(path, read_csv(path)) for path in existing]
    points = unique_points(table_rows, args.lat_column, args.lon_column)
    if not points:
        raise SystemExit("No finite fish lat/lon values found.")

    lat0 = sum(lat for lat, _ in points) / len(points)
    lon0 = sum(lon for _, lon in points) / len(points)
    print(f"Tables: {len(existing):,}", flush=True)
    print(f"Unique fish lat/lon points: {len(points):,}", flush=True)
    print(f"Projection origin: lat={lat0:.4f}, lon={lon0:.4f}", flush=True)

    starts, ends = read_shoreline_segments(args.shoreline_geojson, lat0, lon0)
    print(f"Shoreline segments: {len(starts):,}", flush=True)
    distances = compute_distances(points, starts, ends, lat0, lon0, args.candidate_segments)

    crm = MultiCrmSampler(args.crm_nc or [path for path in DEFAULT_CRM_FILES if path.exists()])
    depths = {point_key(lat, lon): crm.sample(lat, lon) for lat, lon in points}

    for path, rows in table_rows:
        update_table(path, rows, distances, depths, args.lat_column, args.lon_column, args.output_suffix)


class MultiCrmSampler:
    def __init__(self, paths: list[Path]):
        if not paths:
            raise SystemExit("No CRM NetCDF files found. Pass one or more --crm-nc paths.")
        self.samplers = [CrmSampler(path) for path in paths]

    def sample(self, lat: float, lon: float) -> tuple[float, float]:
        for sampler in self.samplers:
            if sampler.contains(lat, lon):
                depth, elevation = sampler.sample(lat, lon)
                if math.isfinite(depth):
                    return depth, elevation
        return float("nan"), float("nan")


class CrmSampler:
    def __init__(self, path: Path):
        self.handle = h5py.File(path, "r")
        self.lat = self.handle["lat"][:]
        self.lon = self.handle["lon"][:]
        self.z = self.handle["z"]
        fill = self.z.attrs.get("_FillValue", -99999.0)
        self.fill_value = float(fill[0] if hasattr(fill, "__len__") else fill)
        self.lat_ascending = bool(self.lat[-1] > self.lat[0])
        self.lon_ascending = bool(self.lon[-1] > self.lon[0])
        print(f"Opened CRM: {path}", flush=True)
        print(f"  lat range: {self.lat.min():.4f} to {self.lat.max():.4f} ({len(self.lat):,})", flush=True)
        print(f"  lon range: {self.lon.min():.4f} to {self.lon.max():.4f} ({len(self.lon):,})", flush=True)

    def contains(self, lat: float, lon: float) -> bool:
        return bool(
            math.isfinite(lat)
            and math.isfinite(lon)
            and self.lat.min() <= lat <= self.lat.max()
            and self.lon.min() <= lon <= self.lon.max()
        )

    def sample(self, lat: float, lon: float) -> tuple[float, float]:
        if not math.isfinite(lat) or not math.isfinite(lon):
            return float("nan"), float("nan")
        if lat < self.lat.min() or lat > self.lat.max() or lon < self.lon.min() or lon > self.lon.max():
            return float("nan"), float("nan")
        i = nearest_index(self.lat, lat, self.lat_ascending)
        j = nearest_index(self.lon, lon, self.lon_ascending)
        elevation = float(self.z[i, j])
        if not math.isfinite(elevation) or elevation == self.fill_value:
            return float("nan"), float("nan")
        return max(0.0, -elevation), elevation


def nearest_index(values: np.ndarray, value: float, ascending: bool) -> int:
    if ascending:
        idx = int(np.searchsorted(values, value))
    else:
        idx = len(values) - int(np.searchsorted(values[::-1], value))
    candidates = [max(0, min(len(values) - 1, idx))]
    candidates.append(max(0, candidates[0] - 1))
    candidates.append(min(len(values) - 1, candidates[0] + 1))
    return min(set(candidates), key=lambda k: abs(float(values[k]) - value))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def unique_points(table_rows: list[tuple[Path, list[dict[str, str]]]], lat_column: str | None, lon_column: str | None) -> list[tuple[float, float]]:
    points = {}
    for path, rows in table_rows:
        for row in rows:
            lat, lon = row_lat_lon(row, lat_column, lon_column)
            if math.isfinite(lat) and math.isfinite(lon):
                points[point_key(lat, lon)] = (lat, lon)
        print(f"{path}: rows={len(rows):,}", flush=True)
    return list(points.values())


def row_lat_lon(row: dict[str, str], lat_column: str | None, lon_column: str | None) -> tuple[float, float]:
    lat_candidates = [lat_column] if lat_column else ["fish_lat", "LAT_DD", "lat", "latitude"]
    lon_candidates = [lon_column] if lon_column else ["fish_lon", "LON_DD", "lon", "longitude"]
    lat = first_finite(row, lat_candidates)
    lon = first_finite(row, lon_candidates)
    return lat, lon


def first_finite(row: dict[str, str], columns: list[str | None]) -> float:
    for col in columns:
        if not col:
            continue
        value = parse_float(row.get(col, ""))
        if math.isfinite(value):
            return value
    return float("nan")


def read_shoreline_segments(path: Path, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as f:
        data = json.load(f)
    starts = []
    ends = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        if geometry.get("type") == "Polygon":
            polygons = [coords]
        elif geometry.get("type") == "MultiPolygon":
            polygons = coords
        else:
            continue
        for polygon in polygons:
            for ring in polygon:
                add_ring_segments(ring, starts, ends, lat0, lon0)
    if not starts:
        raise SystemExit(f"No polygon ring segments found in {path}")
    return np.asarray(starts, dtype=np.float64), np.asarray(ends, dtype=np.float64)


def add_ring_segments(ring, starts, ends, lat0: float, lon0: float) -> None:
    if len(ring) < 2:
        return
    points = [project(lon, lat, lat0, lon0) for lon, lat, *_ in ring]
    for a, b in zip(points[:-1], points[1:]):
        if a != b:
            starts.append(a)
            ends.append(b)


def compute_distances(points, starts, ends, lat0: float, lon0: float, candidate_segments: int) -> dict[tuple[float, float], float]:
    mids = (starts + ends) / 2.0
    tree = cKDTree(mids)
    k = min(candidate_segments, len(starts))
    distances = {}
    for idx, (lat, lon) in enumerate(points, start=1):
        point = np.asarray(project(lon, lat, lat0, lon0), dtype=np.float64)
        _, indices = tree.query(point, k=k)
        indices = np.atleast_1d(indices)
        distances[point_key(lat, lon)] = min_distance_to_segments(point, starts[indices], ends[indices])
        if idx % 500 == 0:
            print(f"  computed {idx:,}/{len(points):,} shore distances", flush=True)
    return distances


def min_distance_to_segments(point: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> float:
    vectors = ends - starts
    lengths2 = np.sum(vectors * vectors, axis=1)
    offsets = point - starts
    t = np.divide(np.sum(offsets * vectors, axis=1), lengths2, out=np.zeros_like(lengths2), where=lengths2 > 0)
    t = np.clip(t, 0.0, 1.0)
    closest = starts + vectors * t[:, None]
    return float(np.min(np.sqrt(np.sum((closest - point) ** 2, axis=1))))


def update_table(
    path: Path,
    rows: list[dict[str, str]],
    distances: dict[tuple[float, float], float],
    depths: dict[tuple[float, float], tuple[float, float]],
    lat_column: str | None,
    lon_column: str | None,
    output_suffix: str,
) -> None:
    if not rows:
        return
    out_path = output_path(path, output_suffix)
    fieldnames = list(dict.fromkeys(col for row in rows for col in row))
    insert_after = insert_after_column(fieldnames)
    for col in ["distance_to_shore_km", "log10_distance_to_shore_km", "ocean_depth_m", "log10_ocean_depth_m"]:
        if col not in fieldnames:
            insert_at = fieldnames.index(insert_after) + 1 if insert_after in fieldnames else len(fieldnames)
            fieldnames.insert(insert_at, col)
            insert_after = col

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            row = dict(row)
            lat, lon = row_lat_lon(row, lat_column, lon_column)
            key = point_key(lat, lon)
            distance = distances.get(key, float("nan"))
            depth, _ = depths.get(key, (float("nan"), float("nan")))
            row["distance_to_shore_km"] = format_float(distance)
            row["log10_distance_to_shore_km"] = format_float(math.log10(distance)) if distance > 0 else ""
            row["ocean_depth_m"] = format_float(depth)
            row["log10_ocean_depth_m"] = format_float(math.log10(depth)) if depth > 0 else ""
            writer.writerow(row)
    print(f"Wrote: {out_path}", flush=True)


def output_path(path: Path, suffix: str) -> Path:
    if not suffix:
        return path
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def insert_after_column(fieldnames: list[str]) -> str:
    for col in ["fish_lon", "LON_DD", "lon", "longitude"]:
        if col in fieldnames:
            return col
    return fieldnames[-1]


def project(lon: float, lat: float, lat0: float, lon0: float) -> tuple[float, float]:
    x = (lon - lon0) * 111.320 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 110.574
    return x, y


def point_key(lat: float, lon: float) -> tuple[float, float]:
    return (round(lat, 8), round(lon, 8))


def parse_float(value: str | None) -> float:
    try:
        parsed = float(value or "nan")
    except ValueError:
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def format_float(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:.8g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, action="append", help="Fish CSV table/manifest to update. Defaults to GF, FWC FIM, and CRCP Granite manifests.")
    parser.add_argument("--lat-column", help="Optional explicit latitude column. Defaults to fish_lat, LAT_DD, lat, latitude.")
    parser.add_argument("--lon-column", help="Optional explicit longitude column. Defaults to fish_lon, LON_DD, lon, longitude.")
    parser.add_argument("--shoreline-geojson", type=Path, default=DEFAULT_GEOJSON)
    parser.add_argument("--crm-nc", type=Path, action="append", help="CRM NetCDF file. Can be repeated. Defaults to existing crm_vol3_2023.nc and crm_vol4_2023.nc.")
    parser.add_argument("--candidate-segments", type=int, default=4096)
    parser.add_argument("--output-suffix", default="", help="Optional suffix before .csv. Default updates input tables in place.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
