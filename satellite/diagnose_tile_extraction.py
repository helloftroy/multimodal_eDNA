#!/usr/bin/env python3
"""Diagnose why an OLCI product produces zero Granite tiles.

This script does not save .npz tiles. It opens one downloaded OL_2_WFR product,
checks the requested bbox, checks the WQSF valid-ocean fraction, and reports how
many 42x42 tile windows would survive extraction.

Example:
    python diagnose_tile_extraction.py \
      --olci-name S3A_OL_2_WFR____20160427T160136_20160427T160336_20210703T080532_0119_003_268______MAR_R_NT_003.SEN3
"""

from __future__ import annotations

import argparse
import math
import zipfile
from pathlib import Path

import numpy as np

from extract_tiles import (
    PRODUCTS_DIR,
    TILE_SIZE,
    load_geo,
    load_wqsf,
    ocean_pixel_mask,
    tile_in_bbox,
)


def main() -> None:
    args = parse_args()
    zip_path = resolve_product_path(args.olci_name)
    sen3_dir = unzip_if_needed(zip_path)
    if sen3_dir is None:
        raise SystemExit(f"Could not find or unzip {zip_path}")

    geo_path = sen3_dir / "geo_coordinates.nc"
    wqsf_path = sen3_dir / "wqsf.nc"
    if not geo_path.exists() or not wqsf_path.exists():
        raise SystemExit(f"Missing geo_coordinates.nc or wqsf.nc in {sen3_dir}")

    lat, lon = load_geo(geo_path)
    valid_mask = ocean_pixel_mask(load_wqsf(wqsf_path))
    bbox = (args.bbox_west, args.bbox_south, args.bbox_east, args.bbox_north)

    print(f"Product: {sen3_dir.name}")
    print(f"Swath shape: {lat.shape[0]} rows x {lat.shape[1]} cols")
    print(f"Swath lat range: {np.nanmin(lat):.4f} to {np.nanmax(lat):.4f}")
    print(f"Swath lon range: {np.nanmin(lon):.4f} to {np.nanmax(lon):.4f}")
    print(f"Requested bbox: west={bbox[0]}, south={bbox[1]}, east={bbox[2]}, north={bbox[3]}")
    print(f"Minimum valid fraction: {args.min_valid:.2f}")
    print()

    stats = diagnose_tiles(lat, lon, valid_mask, bbox, args.min_valid)
    for key, value in stats.items():
        print(f"{key}: {value}")

    if stats["saved_tile_windows"] == 0:
        print("\nMost likely zero-tile reason:")
        if stats["tile_centers_in_bbox"] == 0:
            print("  No 42x42 tile centers fall inside the requested bbox.")
        elif stats["bbox_tiles_passing_valid_fraction"] == 0:
            print("  Tiles overlap the bbox, but none pass the valid-ocean/cloud quality threshold.")
        else:
            print("  Bbox/quality checks look okay; inspect missing reflectance bands or write permissions.")


def diagnose_tiles(
    lat: np.ndarray,
    lon: np.ndarray,
    valid_mask: np.ndarray,
    bbox: tuple[float, float, float, float],
    min_valid: float,
) -> dict[str, str | int]:
    n_rows, n_cols = lat.shape
    total = 0
    in_bbox = 0
    pass_valid = 0
    saved = 0
    valid_fracs_in_bbox: list[float] = []
    centers: list[tuple[float, float]] = []

    for tile_row in range(0, n_rows - TILE_SIZE + 1, TILE_SIZE):
        for tile_col in range(0, n_cols - TILE_SIZE + 1, TILE_SIZE):
            total += 1
            r0, r1 = tile_row, tile_row + TILE_SIZE
            c0, c1 = tile_col, tile_col + TILE_SIZE
            tile_lat = lat[r0:r1, c0:c1]
            tile_lon = lon[r0:r1, c0:c1]
            tile_valid = valid_mask[r0:r1, c0:c1]
            valid_fraction = float(tile_valid.mean())
            if valid_fraction >= min_valid:
                pass_valid += 1
            if tile_in_bbox(tile_lat, tile_lon, bbox):
                in_bbox += 1
                valid_fracs_in_bbox.append(valid_fraction)
                centers.append((float(np.nanmean(tile_lat)), float(np.nanmean(tile_lon))))
                if valid_fraction >= min_valid:
                    saved += 1

    return {
        "total_42x42_tile_windows": total,
        "tile_windows_passing_valid_fraction_anywhere": pass_valid,
        "tile_centers_in_bbox": in_bbox,
        "bbox_tiles_passing_valid_fraction": saved,
        "saved_tile_windows": saved,
        "bbox_valid_fraction_min_median_max": summarize(valid_fracs_in_bbox),
        "bbox_tile_center_lat_min_max": summarize([c[0] for c in centers]),
        "bbox_tile_center_lon_min_max": summarize([c[1] for c in centers]),
    }


def summarize(values: list[float]) -> str:
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return "NA"
    arr = np.array(values, dtype=np.float32)
    return f"{float(arr.min()):.4f}, {float(np.median(arr)):.4f}, {float(arr.max()):.4f}"


def resolve_product_path(name: str) -> Path:
    name = name.strip()
    if name.endswith(".zip"):
        return Path(name) if "/" in name else PRODUCTS_DIR / name
    if name.endswith(".SEN3"):
        return PRODUCTS_DIR / f"{name}.zip"
    return PRODUCTS_DIR / f"{name}.SEN3.zip"


def unzip_if_needed(zip_path: Path) -> Path | None:
    sen3_dir = zip_path.with_suffix("")
    if sen3_dir.exists():
        return sen3_dir
    if not zip_path.exists():
        print(f"Not on disk: {zip_path}")
        return None
    print(f"Unzipping for diagnosis: {zip_path.name}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(zip_path.parent)
    return sen3_dir if sen3_dir.exists() else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--olci-name", required=True, help="OLCI product name, .SEN3 name, .zip name, or path.")
    parser.add_argument("--min-valid", type=float, default=0.8)
    parser.add_argument("--bbox-west", type=float, default=-83.2)
    parser.add_argument("--bbox-east", type=float, default=-79.9)
    parser.add_argument("--bbox-south", type=float, default=24.4)
    parser.add_argument("--bbox-north", type=float, default=27.2)
    return parser.parse_args()


if __name__ == "__main__":
    main()
