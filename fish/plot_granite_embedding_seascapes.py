#!/usr/bin/env python3
"""Plot GF Granite embedding PCA scores colored by NOAA seascape class."""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import netcdf_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match Granite fish embedding PCA rows to seascape classes and plot PC1 vs PC2."
    )
    parser.add_argument(
        "--bundle-zip",
        default="../../gf_granite_fish_embeddings_bundle.zip",
        help="Zip bundle from extract_granite_fish_embeddings.py.",
    )
    parser.add_argument(
        "--seascape-nc",
        default="../../seascapes_8day_gf_201605_202408.nc",
        help="NOAA AOML ERDDAP seascape NetCDF subset.",
    )
    parser.add_argument(
        "--out-dir",
        default="visuals/granite_embeddings",
        help="Output directory for matched CSV and figures.",
    )
    parser.add_argument(
        "--time-column",
        default="tile_date",
        choices=["tile_date", "fish_time"],
        help="Bundle metadata time column used for seascape matching.",
    )
    parser.add_argument(
        "--lat-column",
        default="tile_lat",
        choices=["tile_lat", "fish_lat"],
        help="Bundle metadata latitude column used for seascape matching.",
    )
    parser.add_argument(
        "--lon-column",
        default="tile_lon",
        choices=["tile_lon", "fish_lon"],
        help="Bundle metadata longitude column used for seascape matching.",
    )
    parser.add_argument(
        "--max-time-gap-days",
        type=float,
        default=5.0,
        help="Rows farther than this from the nearest seascape time are marked unmatched.",
    )
    return parser.parse_args()


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def read_bundle(bundle_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(bundle_zip) as zf:
        metadata = pd.read_csv(zf.open("metadata.csv"))
        scores = pd.read_csv(zf.open("pca_scores.csv"))
    if len(metadata) != len(scores):
        raise ValueError(f"metadata rows ({len(metadata)}) != PCA score rows ({len(scores)})")
    pc_cols = [c for c in scores.columns if c.startswith("embedding_PC")]
    keep_score_cols = [c for c in pc_cols if c in {"embedding_PC1", "embedding_PC2"}]
    if len(keep_score_cols) != 2:
        raise ValueError("pca_scores.csv must contain embedding_PC1 and embedding_PC2")
    return pd.concat([metadata.reset_index(drop=True), scores[keep_score_cols].reset_index(drop=True)], axis=1)


def read_class_labels(nc_path: Path) -> dict[int, str]:
    labels: dict[int, str] = {}
    with netcdf_file(nc_path, "r", mmap=False) as nc:
        comment = _decode(nc.variables["CLASS"]._attributes.get("comment", ""))
    for line in comment.splitlines():
        match = re.match(r"^(\d+)\|([^|]+)\|", line)
        if match:
            labels[int(match.group(1))] = match.group(2).strip()
    return labels


def match_seascapes(
    rows: pd.DataFrame,
    nc_path: Path,
    time_column: str,
    lat_column: str,
    lon_column: str,
    max_time_gap_days: float,
) -> pd.DataFrame:
    matched = rows.copy()
    with netcdf_file(nc_path, "r", mmap=False) as nc:
        times_raw = np.asarray(nc.variables["time"].data, dtype=np.float64)
        units = _decode(nc.variables["time"].units)
        if units != "seconds since 1970-01-01T00:00:00Z":
            raise ValueError(f"Unsupported time units: {units}")
        sea_times = pd.to_datetime(times_raw, unit="s", utc=True)
        lats = np.asarray(nc.variables["latitude"].data, dtype=np.float64)
        lons = np.asarray(nc.variables["longitude"].data, dtype=np.float64)
        sea_class = np.asarray(nc.variables["CLASS"].data)
        sea_prob = np.asarray(nc.variables["P"].data, dtype=np.float32)

    sample_times = pd.to_datetime(matched[time_column], errors="coerce", utc=True)
    sample_secs = sample_times.astype("int64").to_numpy(dtype=np.float64) / 1e9
    sea_secs = sea_times.astype("int64").to_numpy(dtype=np.float64) / 1e9

    time_idx = np.searchsorted(sea_secs, sample_secs)
    time_idx = np.clip(time_idx, 1, len(sea_secs) - 1)
    before = time_idx - 1
    after = time_idx
    use_after = np.abs(sea_secs[after] - sample_secs) < np.abs(sea_secs[before] - sample_secs)
    nearest_time_idx = np.where(use_after, after, before)

    nearest_lat_idx = np.abs(lats[:, None] - matched[lat_column].to_numpy(dtype=np.float64)[None, :]).argmin(axis=0)
    nearest_lon_idx = np.abs(lons[:, None] - matched[lon_column].to_numpy(dtype=np.float64)[None, :]).argmin(axis=0)

    classes = sea_class[nearest_time_idx, nearest_lat_idx, nearest_lon_idx].astype(np.int16)
    probs = sea_prob[nearest_time_idx, nearest_lat_idx, nearest_lon_idx].astype(np.float32)
    time_gap_days = np.abs(sea_secs[nearest_time_idx] - sample_secs) / 86400.0
    matched_ok = np.isfinite(sample_secs) & (time_gap_days <= max_time_gap_days) & (classes > 0)

    matched["seascape_nearest_class_raw"] = classes
    matched["seascape_nearest_probability_raw"] = probs
    matched["seascape_class"] = np.where(matched_ok, classes, np.nan)
    matched["seascape_probability"] = np.where(matched_ok, probs, np.nan)
    matched["seascape_time"] = sea_times[nearest_time_idx].astype(str)
    matched["seascape_time_gap_days"] = time_gap_days
    matched["seascape_lat"] = lats[nearest_lat_idx]
    matched["seascape_lon"] = lons[nearest_lon_idx]
    return matched


def plot_pc_scatter(matched: pd.DataFrame, labels: dict[int, str], out_png: Path) -> None:
    plot_df = matched.dropna(subset=["embedding_PC1", "embedding_PC2", "seascape_class"]).copy()
    plot_df["seascape_class"] = plot_df["seascape_class"].astype(int)
    classes = sorted(plot_df["seascape_class"].unique())
    cmap = plt.get_cmap("tab20", max(len(classes), 1))

    fig, ax = plt.subplots(figsize=(10.5, 7.5), constrained_layout=True)
    for i, class_id in enumerate(classes):
        sub = plot_df[plot_df["seascape_class"] == class_id]
        label = labels.get(class_id, f"Class {class_id}")
        ax.scatter(
            sub["embedding_PC1"],
            sub["embedding_PC2"],
            s=18,
            alpha=0.72,
            color=cmap(i),
            edgecolors="none",
            label=f"{class_id}: {label} (n={len(sub)})",
        )

    ax.axhline(0, color="#d0d0d0", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#d0d0d0", linewidth=0.8, zorder=0)
    ax.set_xlabel("Granite embedding PC1")
    ax.set_ylabel("Granite embedding PC2")
    ax.set_title("GF fish-paired Granite tile embeddings by seascape class")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    ax.grid(True, color="#ececec", linewidth=0.7)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    bundle_zip = Path(args.bundle_zip)
    seascape_nc = Path(args.seascape_nc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_bundle(bundle_zip)
    labels = read_class_labels(seascape_nc)
    matched = match_seascapes(
        rows,
        seascape_nc,
        args.time_column,
        args.lat_column,
        args.lon_column,
        args.max_time_gap_days,
    )
    matched["seascape_label"] = matched["seascape_class"].map(
        lambda x: labels.get(int(x), "") if pd.notna(x) else ""
    )

    csv_path = out_dir / "gf_granite_embedding_pcs_seascape_matched.csv"
    png_path = out_dir / "gf_granite_embedding_pc1_pc2_by_seascape.png"
    counts_path = out_dir / "gf_granite_embedding_seascape_counts.csv"

    matched.to_csv(csv_path, index=False)
    (
        matched.groupby(["seascape_class", "seascape_label"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .to_csv(counts_path, index=False)
    )
    plot_pc_scatter(matched, labels, png_path)

    matched_n = int(matched["seascape_class"].notna().sum())
    print(f"Rows: {len(matched)}")
    print(f"Matched seascape rows: {matched_n}")
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {counts_path}")
    print(f"Wrote: {png_path}")


if __name__ == "__main__":
    main()
