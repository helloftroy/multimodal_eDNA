#!/usr/bin/env python3
"""Extract 42x42 ocean-only tiles from downloaded Sentinel-3 products.

For each OL_2_WFR granule:
  - Reads the 16 OLCI reflectance bands (Oa01-Oa12, Oa16, Oa17, Oa18, Oa21)
  - Reads pixel quality flags (wqsf.nc) and keeps only pure-ocean tiles
  - Looks for a matching SL_2_WST product (same satellite, overlapping time)
    to add SST as a 17th channel; tiles without a SLSTR match get NaN for that channel

Each band is normalized with Granite's per-channel mean/std before saving.
Output tiles are saved as .npz files under granite_data/tiles/YYYY/MM/.
Each .npz contains:
  data        float32 (17, 42, 42) — normalized; bands 0-15 OLCI, band 16 SST
  valid_mask  bool    (42, 42)     — True where WQSF flags the pixel as valid ocean
  date        str 0-d              — ISO-8601 granule start time
  lat_center  float32 0-d
  lon_center  float32 0-d
  granule_id  str 0-d              — source OL_2_WFR product name

Usage:
    python extract_tiles.py
    python extract_tiles.py --limit 5      # process only first 5 OLCI products
    python extract_tiles.py --min-valid 0.8  # keep tiles where ≥80% pixels are valid
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError as exc:
    raise SystemExit(
        "h5py is required. Run with:\n"
        "/Users/hellpark/miniforge3/bin/python extract_tiles.py"
    ) from exc

CATALOGUE_CSV = Path(__file__).resolve().parent / "granite_data" / "catalogue.csv"
TILES_DIR = Path(__file__).resolve().parent / "granite_data" / "tiles"
PRODUCTS_DIR = Path(__file__).resolve().parent / "granite_data" / "products"

TILE_SIZE = 42  # pixels — matches ibm-granite/granite-geospatial-ocean

# OLCI reflectance band file stems in acquisition order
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

# WQSF flags from wqsf.nc (uint64 per pixel)
_WQSF_WATER           = np.uint64(2)
_WQSF_REJECT = np.uint64(
    1           # INVALID
    | 4         # LAND
    | 8         # CLOUD
    | 16        # SNOW_ICE
    | 32        # INLAND_WATER
    | 64        # COASTLINE
    | 512       # SUSPECT
    | 2048      # SATURATED
    | 8388608   # CLOUD_AMBIGUOUS
    | 16777216  # CLOUD_MARGIN
    | 262144    # AC_FAIL
)

REJECT_FLAG_BITS = {
    "INVALID": np.uint64(1),
    "LAND": np.uint64(4),
    "CLOUD": np.uint64(8),
    "SNOW_ICE": np.uint64(16),
    "INLAND_WATER": np.uint64(32),
    "COASTLINE": np.uint64(64),
    "SUSPECT": np.uint64(512),
    "SATURATED": np.uint64(2048),
    "HIGHGLINT": np.uint64(8192),
    "AC_FAIL": np.uint64(262144),
    "OCNN_FAIL": np.uint64(1048576),
    "CLOUD_AMBIGUOUS": np.uint64(8388608),
    "CLOUD_MARGIN": np.uint64(16777216),
}

# SLSTR quality_level: 4=acceptable, 5=best
SLSTR_MIN_QUALITY = 4

# Max time gap between OLCI and SLSTR start times to consider them paired
SLSTR_MATCH_SECONDS = 60 * 60  # 1 hour — same-orbit pass

# ---------------------------------------------------------------------------
# Normalization constants — physical-unit space
# ---------------------------------------------------------------------------
# OLCI: per-band mean and std in physical reflectance units (after the nc
# file's scale_factor and add_offset are applied).  Values are from the
# Granite Geospatial Ocean pretraining dataset.
# Band order matches OLCI_BAND_STEMS: Oa01-Oa12, Oa16, Oa17, Oa18, Oa21.
OLCI_MEANS = np.array([
    0.0235427398,   0.0226303495,   0.0199877248,   0.0166938124,
    0.0119924026,   0.00767917988,  0.00251636861,  0.00189688827,
    0.00192718330,  0.00190564570,  0.00103529217,  0.000566890440,
    0.000595696267, 0.000402757423, 0.000423631744, 0.000105166233,
], dtype=np.float32)

OLCI_STDS = np.array([
    0.00776708,  0.00733259,  0.00633057,  0.00615707,
    0.00610327,  0.00663780,  0.00539699,  0.00511585,
    0.00507850,  0.00507704,  0.00484563,  0.00415998,
    0.00441236,  0.00408463,  0.00400387,  0.00370793,
], dtype=np.float32)

# SST: physical Kelvin, from the Granite Geospatial Ocean pretraining dataset.
SST_MEAN_K = np.float32(293.908469)
SST_STD_K  = np.float32(2.67577808)


@dataclass
class CatalogueRow:
    product_id: str
    product_name: str
    product_type: str
    satellite: str
    start_utc: datetime
    download_path: Path
    paired_product_id: str = ""


def main() -> None:
    args = parse_args()
    catalogue = load_catalogue()

    olci_rows = [r for r in catalogue if r.product_type == "OL_2_WFR"]
    slstr_rows = [r for r in catalogue if r.product_type == "SL_2_WST"]

    total_olci = len(olci_rows)
    if args.olci_start:
        olci_rows = olci_rows[args.olci_start:]
    if args.limit:
        olci_rows = olci_rows[: args.limit]

    available_olci = [r for r in olci_rows if r.download_path.exists()]
    print(f"{len(available_olci)}/{len(olci_rows)} OLCI products on disk")
    print(f"{sum(1 for r in slstr_rows if r.download_path.exists())} SLSTR products on disk")
    if olci_rows:
        first = args.olci_start + 1
        last = args.olci_start + len(olci_rows)
        print(f"OLCI extraction batch: {first}-{last} of {total_olci}")
    bbox = (args.bbox_west, args.bbox_south, args.bbox_east, args.bbox_north)
    print(f"Tile bbox: west={bbox[0]}, south={bbox[1]}, east={bbox[2]}, north={bbox[3]}")

    slstr_by_id = {r.product_id: r for r in slstr_rows}
    matched_slstr = {
        r.product_id: paired_slstr_from_catalogue(r, slstr_by_id, slstr_rows)
        for r in available_olci
    }
    slstr_use_counts: dict[str, int] = {}
    for slstr_row in matched_slstr.values():
        if slstr_row is not None and slstr_row.download_path.exists():
            slstr_use_counts[slstr_row.product_id] = slstr_use_counts.get(slstr_row.product_id, 0) + 1

    total_tiles = 0
    for i, olci_row in enumerate(available_olci, start=1):
        slstr_row = matched_slstr[olci_row.product_id]
        n = process_olci_product(olci_row, slstr_row, args.min_valid, bbox)
        total_tiles += n
        print(
            f"[extract {i}/{len(available_olci)} | remaining {len(available_olci) - i}] "
            f"{olci_row.product_name}: "
            f"{n} tiles saved (running total {total_tiles})",
            flush=True,
        )
        if not args.keep_products:
            cleanup_product_files(olci_row)
            if slstr_row is not None:
                slstr_use_counts[slstr_row.product_id] -= 1
                if slstr_use_counts[slstr_row.product_id] == 0:
                    cleanup_product_files(slstr_row)

    print(f"\nDone. {total_tiles} tiles saved to {TILES_DIR}")


def process_olci_product(
    olci_row: CatalogueRow,
    slstr_row: CatalogueRow | None,
    min_valid_fraction: float,
    bbox: tuple[float, float, float, float],
) -> int:
    sen3_dir = unzip_if_needed(olci_row.download_path)
    if sen3_dir is None:
        return 0

    geo_path = sen3_dir / "geo_coordinates.nc"
    wqsf_path = sen3_dir / "wqsf.nc"
    if not geo_path.exists() or not wqsf_path.exists():
        print(f"  missing geo or wqsf: {sen3_dir.name}")
        return 0

    lat, lon = load_geo(geo_path)
    wqsf = load_wqsf(wqsf_path)
    valid_mask = ocean_pixel_mask(wqsf)

    bands = load_olci_bands(sen3_dir)
    if bands is None:
        print(f"  missing reflectance bands: {sen3_dir.name}")
        return 0

    sst_array, sst_lat, sst_lon, sst_quality = (None, None, None, None)
    if slstr_row is not None and slstr_row.download_path.exists():
        sst_array, sst_lat, sst_lon, sst_quality = load_slstr_sst(slstr_row.download_path)

    out_dir = tile_output_dir(olci_row)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_rows, n_cols = lat.shape
    n_tiles = 0
    total_windows = 0
    bbox_windows = 0
    valid_anywhere_windows = 0
    bbox_valid_fractions: list[float] = []
    failed_bbox_flag_counts = {name: 0 for name in REJECT_FLAG_BITS}
    failed_bbox_pixels = 0

    for tile_row in range(0, n_rows - TILE_SIZE + 1, TILE_SIZE):
        for tile_col in range(0, n_cols - TILE_SIZE + 1, TILE_SIZE):
            total_windows += 1
            r0, r1 = tile_row, tile_row + TILE_SIZE
            c0, c1 = tile_col, tile_col + TILE_SIZE

            tile_valid = valid_mask[r0:r1, c0:c1]
            tile_lat = lat[r0:r1, c0:c1]
            tile_lon = lon[r0:r1, c0:c1]

            valid_fraction = float(tile_valid.mean())
            if valid_fraction >= min_valid_fraction:
                valid_anywhere_windows += 1

            if not tile_in_bbox(tile_lat, tile_lon, bbox):
                continue

            bbox_windows += 1
            bbox_valid_fractions.append(valid_fraction)
            if valid_fraction < min_valid_fraction:
                failed_tile_flags = wqsf[r0:r1, c0:c1]
                failed_bbox_pixels += failed_tile_flags.size
                for name, bit in REJECT_FLAG_BITS.items():
                    failed_bbox_flag_counts[name] += int(((failed_tile_flags & bit) != 0).sum())
                continue

            olci_tile = bands[:, r0:r1, c0:c1]  # (16, 42, 42)

            if sst_array is not None:
                sst_tile = interpolate_sst_to_tile(
                    tile_lat, tile_lon, sst_lat, sst_lon, sst_array, sst_quality
                )
            else:
                sst_tile = np.full((1, TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)

            # Normalize SST from physical Kelvin to z-score; NaN propagates for missing pixels
            sst_tile = (sst_tile - SST_MEAN_K) / SST_STD_K

            # Stack into (17, 42, 42): 16 OLCI reflectances + 1 SST
            data = np.concatenate([olci_tile, sst_tile], axis=0).astype(np.float32)

            tile_name = (
                f"tile_{olci_row.satellite}"
                f"_{olci_row.start_utc.strftime('%Y%m%dT%H%M%S')}"
                f"_{tile_row:05d}_{tile_col:05d}"
            )
            np.savez_compressed(
                out_dir / tile_name,
                data=data,
                valid_mask=tile_valid,
                date=np.array(olci_row.start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
                lat_center=np.array(float(tile_lat.mean()), dtype=np.float32),
                lon_center=np.array(float(tile_lon.mean()), dtype=np.float32),
                granule_id=np.array(olci_row.product_name),
            )
            n_tiles += 1

    if n_tiles == 0:
        print_zero_tile_reason(
            olci_row.product_name,
            total_windows,
            valid_anywhere_windows,
            bbox_windows,
            bbox_valid_fractions,
            failed_bbox_flag_counts,
            failed_bbox_pixels,
            min_valid_fraction,
        )

    return n_tiles


def print_zero_tile_reason(
    product_name: str,
    total_windows: int,
    valid_anywhere_windows: int,
    bbox_windows: int,
    bbox_valid_fractions: list[float],
    failed_bbox_flag_counts: dict[str, int],
    failed_bbox_pixels: int,
    min_valid_fraction: float,
) -> None:
    print(f"  zero tiles for {product_name}")
    print(f"    total 42x42 windows checked: {total_windows}")
    print(f"    windows passing valid threshold anywhere in swath: {valid_anywhere_windows}")
    print(f"    windows with center inside bbox: {bbox_windows}")
    if bbox_windows == 0:
        print("    reason: no tile centers overlap the requested bbox")
        return

    passing_in_bbox = sum(1 for frac in bbox_valid_fractions if frac >= min_valid_fraction)
    print(f"    bbox windows passing valid threshold: {passing_in_bbox}")
    print(f"    bbox valid fraction min/median/max: {summarize_fractions(bbox_valid_fractions)}")
    if passing_in_bbox == 0:
        print("    reason: bbox tiles were below the valid-ocean/cloud threshold")
        print(f"    dominant rejection flags: {format_flag_summary(failed_bbox_flag_counts, failed_bbox_pixels)}")
    else:
        print("    reason: bbox/quality checks passed, so check missing bands or write errors")


def summarize_fractions(values: list[float]) -> str:
    if not values:
        return "NA"
    arr = np.array(values, dtype=np.float32)
    return f"{float(arr.min()):.3f}/{float(np.median(arr)):.3f}/{float(arr.max()):.3f}"


def format_flag_summary(flag_counts: dict[str, int], total_pixels: int) -> str:
    if total_pixels <= 0:
        return "NA"
    ranked = sorted(flag_counts.items(), key=lambda item: item[1], reverse=True)
    parts = []
    for name, count in ranked:
        if count == 0:
            continue
        parts.append(f"{name}={count / total_pixels:.2%}")
        if len(parts) == 4:
            break
    return ", ".join(parts) if parts else "none"


def tile_in_bbox(
    tile_lat: np.ndarray,
    tile_lon: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> bool:
    """Keep tiles whose center falls inside the requested lon/lat bbox."""
    west, south, east, north = bbox
    lat_center = float(np.nanmean(tile_lat))
    lon_center = float(np.nanmean(tile_lon))
    if not math_is_finite(lat_center) or not math_is_finite(lon_center):
        return False
    return south <= lat_center <= north and west <= lon_center <= east


def math_is_finite(value: float) -> bool:
    return not (np.isnan(value) or np.isinf(value))


def load_geo(geo_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(geo_path) as f:
        lat_ds = f["latitude"]
        lon_ds = f["longitude"]
        lat_scale = float(lat_ds.attrs.get("scale_factor", [1.0])[0])
        lon_scale = float(lon_ds.attrs.get("scale_factor", [1.0])[0])
        lat_fill = int(lat_ds.attrs.get("_FillValue", [-2147483648])[0])
        lon_fill = int(lon_ds.attrs.get("_FillValue", [-2147483648])[0])
        lat_raw = lat_ds[:]
        lon_raw = lon_ds[:]

    lat = np.where(lat_raw == lat_fill, np.nan, lat_raw.astype(np.float32) * lat_scale)
    lon = np.where(lon_raw == lon_fill, np.nan, lon_raw.astype(np.float32) * lon_scale)
    return lat.astype(np.float32), lon.astype(np.float32)


def load_wqsf(wqsf_path: Path) -> np.ndarray:
    with h5py.File(wqsf_path) as f:
        return f["WQSF"][:]


def ocean_pixel_mask(wqsf: np.ndarray) -> np.ndarray:
    """True where the pixel is valid open ocean."""
    has_water = (wqsf & _WQSF_WATER) != 0
    no_reject = (wqsf & _WQSF_REJECT) == 0
    return has_water & no_reject


def load_olci_bands(sen3_dir: Path) -> np.ndarray | None:
    """Load and normalize the 16 OLCI reflectance bands. Returns (16, H, W) float32.

    Each band is converted to physical reflectance (raw * scale_factor + add_offset)
    then z-score normalized with Granite's per-band means/stds (OLCI_MEANS, OLCI_STDS).
    Fill pixels (uint16 65535) are set to 0.0; the saved valid_mask distinguishes
    these from genuinely-zero reflectances.
    """
    bands = []
    for i, stem in enumerate(OLCI_BAND_STEMS):
        nc_path = sen3_dir / f"{stem}.nc"
        if not nc_path.exists():
            return None
        with h5py.File(nc_path) as f:
            ds = f[stem]
            scale  = float(ds.attrs.get("scale_factor", [1.0])[0])
            offset = float(ds.attrs.get("add_offset",   [0.0])[0])
            fill   = int(ds.attrs.get("_FillValue",   [65535])[0])
            raw    = ds[:].astype(np.int32)

        is_fill = raw == fill
        physical = raw.astype(np.float32) * scale + offset
        normalized = (physical - OLCI_MEANS[i]) / OLCI_STDS[i]
        normalized[is_fill] = 0.0
        bands.append(normalized)

    return np.stack(bands, axis=0)  # (16, H, W)


def load_slstr_sst(slstr_zip: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | tuple[None, None, None, None]:
    """Load SST, lat, lon, quality arrays from the SL_2_WST .zip product."""
    try:
        sen3_dir = unzip_if_needed(slstr_zip)
        if sen3_dir is None:
            return None, None, None, None

        nc_files = sorted(sen3_dir.glob("*.nc"))
        # The GHRSST L2P file has the long datetime name
        l2p_nc = next((p for p in nc_files if re.search(r"\d{14}-\w+-L2P", p.name)), None)
        if l2p_nc is None:
            return None, None, None, None

        with h5py.File(l2p_nc) as f:
            lat = f["lat"][:].astype(np.float32)      # (nj, ni)
            lon = f["lon"][:].astype(np.float32)

            sst_ds = f["sea_surface_temperature"]
            sst_scale = float(sst_ds.attrs.get("scale_factor", [0.01])[0])
            sst_offset = float(sst_ds.attrs.get("add_offset", [273.15])[0])
            sst_fill = int(sst_ds.attrs.get("_FillValue", [-32768])[0])
            sst_raw = sst_ds[0].astype(np.int32)   # drop time dim: (nj, ni)
            sst = np.where(sst_raw == sst_fill, np.nan, sst_raw.astype(np.float32) * sst_scale + sst_offset)

            quality = f["quality_level"][0].astype(np.int8)  # (nj, ni)

        return sst.astype(np.float32), lat, lon, quality
    except Exception as exc:
        print(f"  SLSTR load failed ({slstr_zip.name}): {exc}")
        return None, None, None, None


def interpolate_sst_to_tile(
    tile_lat: np.ndarray,
    tile_lon: np.ndarray,
    sst_lat: np.ndarray,
    sst_lon: np.ndarray,
    sst: np.ndarray,
    quality: np.ndarray,
) -> np.ndarray:
    """Resample SLSTR SST onto the OLCI tile grid with nearest neighbours.

    SLSTR is ~1 km resolution vs OLCI 300 m, so ~3-4 OLCI pixels share one SLSTR
    pixel. The returned array is always shaped (1, 42, 42), matching the OLCI
    tile dimensions before the 17 channels are stacked. Nearest-neighbour
    resampling preserves quality boundaries without interpolating across bad SST
    pixels.
    """
    lat_min = tile_lat.min() - 0.1
    lat_max = tile_lat.max() + 0.1
    lon_min = tile_lon.min() - 0.1
    lon_max = tile_lon.max() + 0.1

    # Restrict SLSTR search to a local bounding box to keep memory reasonable
    row_ok = (sst_lat >= lat_min) & (sst_lat <= lat_max)
    col_ok = (sst_lon >= lon_min) & (sst_lon <= lon_max)
    region_mask = row_ok & col_ok

    region_rows, region_cols = np.where(region_mask)
    if len(region_rows) == 0:
        return np.full((1, TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)

    # Only keep pixels with acceptable quality
    good = quality[region_rows, region_cols] >= SLSTR_MIN_QUALITY
    region_rows = region_rows[good]
    region_cols = region_cols[good]
    if len(region_rows) == 0:
        return np.full((1, TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)

    cand_lat = sst_lat[region_rows, region_cols]  # (N,)
    cand_lon = sst_lon[region_rows, region_cols]

    # For each OLCI pixel, find the nearest SLSTR candidate
    olci_lat_flat = tile_lat.ravel()[:, np.newaxis]  # (M, 1)
    olci_lon_flat = tile_lon.ravel()[:, np.newaxis]

    # Squared approximate distance (degrees); no need for exact haversine here
    cos_lat = np.cos(np.radians(tile_lat.mean()))
    d2 = (olci_lat_flat - cand_lat) ** 2 + ((olci_lon_flat - cand_lon) * cos_lat) ** 2
    nearest = np.argmin(d2, axis=1)  # (M,)

    nearest_r = region_rows[nearest]
    nearest_c = region_cols[nearest]
    sst_values = sst[nearest_r, nearest_c].reshape(TILE_SIZE, TILE_SIZE)

    return sst_values[np.newaxis].astype(np.float32)


def find_matching_slstr(
    olci_row: CatalogueRow,
    slstr_rows: list[CatalogueRow],
) -> CatalogueRow | None:
    """Find a SLSTR product from the same satellite and overlapping time window."""
    best: CatalogueRow | None = None
    best_gap = float("inf")
    for s in slstr_rows:
        if s.satellite != olci_row.satellite:
            continue
        gap = abs((s.start_utc - olci_row.start_utc).total_seconds())
        if gap < SLSTR_MATCH_SECONDS and gap < best_gap:
            best = s
            best_gap = gap
    return best


def paired_slstr_from_catalogue(
    olci_row: CatalogueRow,
    slstr_by_id: dict[str, CatalogueRow],
    slstr_rows: list[CatalogueRow],
) -> CatalogueRow | None:
    if olci_row.paired_product_id:
        return slstr_by_id.get(olci_row.paired_product_id)
    return find_matching_slstr(olci_row, slstr_rows)


def tile_output_dir(row: CatalogueRow) -> Path:
    return TILES_DIR / f"{row.start_utc.year:04d}" / f"{row.start_utc.month:02d}"


def unzip_if_needed(zip_path: Path) -> Path | None:
    sen3_dir = zip_path.with_suffix("")
    if sen3_dir.exists():
        return sen3_dir

    # Some products unzip to a .SEN3 directory inside the zip
    if not zip_path.exists():
        print(f"  not on disk: {zip_path.name}")
        return None

    print(f"  unzipping: {zip_path.name}")
    try:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(zip_path.parent)
    except zipfile.BadZipFile as exc:
        print(f"  bad zip: {exc}")
        return None

    if sen3_dir.exists():
        return sen3_dir

    matches = sorted(zip_path.parent.glob(f"{zip_path.stem}*.SEN3"))
    if len(matches) == 1:
        return matches[0]

    print(f"  could not find extracted .SEN3 directory for {zip_path.name}")
    return None


def cleanup_product_files(row: CatalogueRow) -> None:
    sen3_dir = row.download_path.with_suffix("")
    if sen3_dir.exists():
        print(f"  deleting extracted product: {sen3_dir.name}")
        shutil.rmtree(sen3_dir)
    if row.download_path.exists():
        print(f"  deleting zip: {row.download_path.name}")
        row.download_path.unlink()


def load_catalogue() -> list[CatalogueRow]:
    if not CATALOGUE_CSV.exists():
        raise SystemExit(f"Catalogue not found: {CATALOGUE_CSV}\nRun search_products.py first.")

    rows = []
    with CATALOGUE_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                start = datetime.fromisoformat(
                    row["start_utc"].replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except ValueError:
                start = datetime(2000, 1, 1, tzinfo=timezone.utc)
            rows.append(
                CatalogueRow(
                    product_id=row["product_id"],
                    product_name=row["product_name"],
                    product_type=row["product_type"],
                    satellite=row["satellite"],
                    start_utc=start,
                    download_path=local_download_path(row),
                    paired_product_id=row.get("paired_product_id", ""),
                )
            )
    return rows


def local_download_path(row: dict[str, str]) -> Path:
    return PRODUCTS_DIR / f"{row['product_name']}.zip"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="Process only the first N OLCI products.")
    p.add_argument(
        "--olci-start",
        type=int,
        default=0,
        help="Zero-based OLCI pair offset for batched download/extract runs.",
    )
    p.add_argument(
        "--min-valid",
        type=float,
        default=0.8,
        dest="min_valid",
        help="Minimum fraction of valid (ocean) pixels per tile [0.0–1.0]. Default 0.8.",
    )
    p.add_argument(
        "--keep-products",
        action="store_true",
        help="Keep downloaded .zip files and extracted .SEN3 folders after tiling.",
    )
    p.add_argument("--bbox-west", type=float, default=-83.2)
    p.add_argument("--bbox-east", type=float, default=-79.9)
    p.add_argument("--bbox-south", type=float, default=24.4)
    p.add_argument("--bbox-north", type=float, default=27.2)
    return p.parse_args()


if __name__ == "__main__":
    main()
