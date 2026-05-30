#!/usr/bin/env python3
"""Extract OLCI 1x1, 3x3, and 5x5 features for SFER physiochem samples."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "satellite"))


DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_CSV = DATA_DIR / "physiochem_olci_manifest.csv"
PRODUCTS_DIR = Path(__file__).resolve().parent / "products"
OUT_CSV = DATA_DIR / "physiochem_training_table.csv"
WINDOW_SIZE = 5
WINDOW_SIZES = (1, 3, 5)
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
EXTRA_MANIFEST_COLUMNS = [
    "rescue_reason",
    "rescue_rank",
    "original_product_name",
    "original_product_start_utc",
]
OLCI_BAND_STEMS = [
    "Oa01_reflectance",
    "Oa02_reflectance",
    "Oa03_reflectance",
    "Oa04_reflectance",
    "Oa05_reflectance",
    "Oa06_reflectance",
    "Oa07_reflectance",
    "Oa08_reflectance",
    "Oa09_reflectance",
    "Oa10_reflectance",
    "Oa11_reflectance",
    "Oa12_reflectance",
    "Oa16_reflectance",
    "Oa17_reflectance",
    "Oa18_reflectance",
    "Oa21_reflectance",
]


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group_by_product(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["product_name"]].append(row)
    return dict(grouped)


def process_product(product_name: str, rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    zip_path = args.products_dir / f"{product_name}.zip"
    sen3_dir = unzip_if_needed(zip_path)
    if sen3_dir is None:
        print(f"  missing product: {zip_path}")
        return []
    try:
        from extract_tiles import load_geo, load_wqsf, ocean_pixel_mask

        lat, lon = load_geo(sen3_dir / "geo_coordinates.nc")
        valid_mask = ocean_pixel_mask(load_wqsf(sen3_dir / "wqsf.nc"))
        bands = load_physical_bands(sen3_dir)
    except Exception as exc:
        print(f"  failed to load product: {exc}")
        return []

    out_rows = []
    for row in rows:
        rr, cc, distance_km = nearest_pixel(
            lat,
            lon,
            float(row["lat"]),
            float(row["lon"]),
            args.search_degrees,
        )
        if rr is None or cc is None:
            continue
        out_rows.append(summarize_windows(row, bands, valid_mask, lat, lon, rr, cc, distance_km, args.window_size))

    if not args.keep_products:
        cleanup_product(zip_path, sen3_dir)
    return out_rows


def load_physical_bands(sen3_dir: Path) -> dict[str, np.ndarray]:
    import h5py

    bands = {}
    for stem in OLCI_BAND_STEMS:
        nc_path = sen3_dir / f"{stem}.nc"
        with h5py.File(nc_path) as f:
            ds = f[stem]
            scale = float(ds.attrs.get("scale_factor", [1.0])[0])
            offset = float(ds.attrs.get("add_offset", [0.0])[0])
            fill = int(ds.attrs.get("_FillValue", [65535])[0])
            raw = ds[:].astype(np.int32)
        arr = raw.astype(np.float32) * scale + offset
        arr[raw == fill] = np.nan
        bands[stem] = arr
    return bands


def nearest_pixel(lat, lon, target_lat, target_lon, search_degrees):
    mask = (
        (lat >= target_lat - search_degrees)
        & (lat <= target_lat + search_degrees)
        & (lon >= target_lon - search_degrees)
        & (lon <= target_lon + search_degrees)
    )
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None, None, float("nan")
    cos_lat = np.cos(np.radians(target_lat))
    d2 = (lat[rows, cols] - target_lat) ** 2 + ((lon[rows, cols] - target_lon) * cos_lat) ** 2
    idx = int(np.argmin(d2))
    rr = int(rows[idx])
    cc = int(cols[idx])
    return rr, cc, haversine_km(target_lat, target_lon, float(lat[rr, cc]), float(lon[rr, cc]))


def summarize_windows(row, bands, valid_mask, lat, lon, rr, cc, distance_km, window_size):
    sample_time = parse_utc(row["sample_time"])
    product_time = parse_utc(row["product_start_utc"])
    feature = {
        "sample_id": row["sample_id"],
        "sample_time": row["sample_time"],
        "sample_year": str(sample_time.year),
        "sample_month": str(sample_time.month),
        "sample_dayofyear": str(sample_time.timetuple().tm_yday),
        "lat": row["lat"],
        "lon": row["lon"],
        "depth": row["depth"],
        "depth_class": row["depth_class"],
        "cruise_id": row["cruise_id"],
        "product_name": row["product_name"],
        "product_start_utc": row["product_start_utc"],
        "product_time_gap_days": row["product_time_gap_days"],
        "product_before_sample": row["product_before_sample"],
        "nearest_pixel_distance_km": f"{distance_km:.4f}",
        "nearest_pixel_lat": f"{float(lat[rr, cc]):.6f}",
        "nearest_pixel_lon": f"{float(lon[rr, cc]):.6f}",
        "product_dayofyear": str(product_time.timetuple().tm_yday),
    }
    for col in EXTRA_MANIFEST_COLUMNS:
        if col in row:
            feature[col] = row[col]
    for size in selected_window_sizes(window_size):
        label = window_label(size)
        r0, r1, c0, c1 = window_bounds(lat.shape, rr, cc, size)
        valid = valid_mask[r0:r1, c0:c1]
        feature[f"window_rows_{label}"] = str(r1 - r0)
        feature[f"window_cols_{label}"] = str(c1 - c0)
        feature[f"valid_fraction_{label}"] = f"{float(valid.mean()):.4f}"
        for stem in OLCI_BAND_STEMS:
            arr = bands[stem][r0:r1, c0:c1]
            usable = arr[valid]
            value = float(np.nanmean(usable)) if usable.size else float("nan")
            feature[f"{band_short_name(stem)}_mean_{label}"] = "" if np.isnan(value) else f"{value:.8g}"
    for target in TARGET_COLUMNS:
        feature[target] = row[target]
    return feature


def selected_window_sizes(max_window_size: int) -> tuple[int, ...]:
    return tuple(size for size in WINDOW_SIZES if size <= max_window_size)


def window_label(size: int) -> str:
    return f"{size}x{size}"


def window_bounds(shape: tuple[int, int], rr: int, cc: int, size: int) -> tuple[int, int, int, int]:
    half = size // 2
    r0 = max(0, rr - half)
    r1 = min(shape[0], rr + half + 1)
    c0 = max(0, cc - half)
    c1 = min(shape[1], cc + half + 1)
    return r0, r1, c0, c1


def unzip_if_needed(zip_path: Path) -> Path | None:
    sen3_dir = zip_path.with_suffix("")
    if sen3_dir.exists():
        return sen3_dir
    if not zip_path.exists():
        return None
    print(f"  unzipping {zip_path.name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(zip_path.parent)
    if sen3_dir.exists():
        return sen3_dir
    matches = sorted(zip_path.parent.glob(f"{zip_path.stem}*.SEN3"))
    return matches[0] if len(matches) == 1 else None


def cleanup_product(zip_path: Path, sen3_dir: Path) -> None:
    if sen3_dir.exists():
        shutil.rmtree(sen3_dir)
    if zip_path.exists():
        zip_path.unlink()


def write_features(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "sample_time",
        "sample_year",
        "sample_month",
        "sample_dayofyear",
        "lat",
        "lon",
        "depth",
        "depth_class",
        "cruise_id",
        "product_name",
        "product_start_utc",
        "product_time_gap_days",
        "product_before_sample",
        "nearest_pixel_distance_km",
        "nearest_pixel_lat",
        "nearest_pixel_lon",
        "product_dayofyear",
    ] + EXTRA_MANIFEST_COLUMNS
    for size in WINDOW_SIZES:
        label = window_label(size)
        fieldnames.extend([f"window_rows_{label}", f"window_cols_{label}", f"valid_fraction_{label}"])
        fieldnames.extend(f"{band_short_name(stem)}_mean_{label}" for stem in OLCI_BAND_STEMS)
    fieldnames.extend(TARGET_COLUMNS)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def band_short_name(stem: str) -> str:
    return re.sub(r"_reflectance$", "", stem)


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def haversine_km(lat1, lon1, lat2, lon2):
    radius_km = 6371.0088
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * radius_km * np.arcsin(np.sqrt(a)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--products-dir", type=Path, default=PRODUCTS_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--search-degrees", type=float, default=0.08)
    parser.add_argument("--keep-products", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    rows = load_manifest(args.manifest_csv)
    if args.limit:
        rows = rows[: args.limit]
    grouped = group_by_product(rows)
    out_rows = []
    for i, (product_name, product_rows) in enumerate(grouped.items(), start=1):
        print(f"[{i}/{len(grouped)}] {product_name}: {len(product_rows)} samples", flush=True)
        out_rows.extend(process_product(product_name, product_rows, args))
    write_features(out_rows, args.out_csv)
    print(f"Wrote {len(out_rows):,} rows to {args.out_csv}")
