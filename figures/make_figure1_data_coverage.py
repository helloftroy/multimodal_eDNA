#!/usr/bin/env python3
"""Make Figure 1 data-coverage panels for the multimodal eDNA project."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "outputs"

FISH_DATASETS = {
    "FWC FIM": ROOT / "tree_model" / "data" / "tree_fwc_fim_olci_manifest.csv",
    "CRCP reef": ROOT / "tree_model" / "data" / "crcp_tree_olci_manifest.csv",
    "Gulf Fish MAXN": ROOT / "fish" / "gf_maxn_top10_granite_manifest.csv",
}

GRANITE_MANIFESTS = [
    ROOT / "fish" / "fwc_fim_top3_granite_manifest.csv",
    ROOT / "fish" / "crcp_top3_granite_manifest.csv",
    ROOT / "fish" / "gf_maxn_top10_granite_manifest.csv",
]

EDNA_METADATA = [
    ROOT.parents[0] / "eDNA_data_sources" / "processed" / "hellinger_nmf_exports" / "16s_replicate_averaged_metadata.csv",
    ROOT.parents[0] / "eDNA_data_sources" / "processed" / "hellinger_nmf_exports" / "18s_replicate_averaged_metadata.csv",
]

SHORELINE = ROOT / "Florida_Shoreline_1to12000_Scale_Polygon.geojson"

METADATA_COLUMNS = {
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
    "tile_path",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "match_day_gap",
    "match_distance_km",
    "region",
    "sub_region",
    "LAB",
    "REFERENCE",
}

COLORS = {
    "FWC FIM": "#2166ac",
    "CRCP reef": "#1b9e77",
    "Gulf Fish MAXN": "#b2182b",
    "eDNA": "#6a3d9a",
    "Satellite match": "#525252",
}


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    set_style()
    fish = load_fish()
    edna = load_edna()
    tiles = load_tile_centers()
    summaries = write_summaries(fish, edna, tiles, out_dir)

    fig_map = make_study_map(fish, edna, tiles)
    save_figure(fig_map, out_dir / "figure_1A_study_map")
    plt.close(fig_map)

    fig_time = make_time_coverage(fish, edna)
    save_figure(fig_time, out_dir / "figure_1B_time_coverage")
    plt.close(fig_time)

    fig_targets = make_target_distribution(fish)
    save_figure(fig_targets, out_dir / "figure_1C_target_distribution")
    plt.close(fig_targets)

    fig_combined = make_combined_figure(fish, edna, tiles)
    save_figure(fig_combined, out_dir / "figure_1_data_coverage")
    plt.close(fig_combined)

    print(f"Wrote figures to {out_dir}")
    print(f"Wrote summary tables: {', '.join(str(p) for p in summaries)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 450,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_fish() -> dict[str, pd.DataFrame]:
    fish: dict[str, pd.DataFrame] = {}
    for name, path in FISH_DATASETS.items():
        df = pd.read_csv(path)
        df["dataset"] = name
        df["date"] = pd.to_datetime(df["fish_time"], errors="coerce", utc=True)
        df["lat"] = pd.to_numeric(df["fish_lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["fish_lon"], errors="coerce")
        fish[name] = df.dropna(subset=["date", "lat", "lon"]).copy()
    return fish


def load_edna() -> pd.DataFrame:
    frames = []
    for path in EDNA_METADATA:
        assay = "16S" if path.name.startswith("16s") else "18S"
        df = pd.read_csv(path)
        df["assay"] = assay
        frames.append(df)
    edna = pd.concat(frames, ignore_index=True)
    edna["date"] = pd.to_datetime(edna["eventDateZulu"], errors="coerce", utc=True)
    edna["lat"] = pd.to_numeric(edna["lat"], errors="coerce")
    edna["lon"] = pd.to_numeric(edna["lon"], errors="coerce")
    subset = ["group_id"] if "group_id" in edna.columns else ["date", "lat", "lon", "materialSampleID"]
    return edna.dropna(subset=["date", "lat", "lon"]).drop_duplicates(subset=subset).copy()


def load_tile_centers() -> pd.DataFrame:
    frames = []
    for path in GRANITE_MANIFESTS:
        df = pd.read_csv(path, usecols=lambda c: c in {"tile_path", "tile_date", "tile_lat", "tile_lon"})
        frames.append(df)
    tiles = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["tile_path"])
    tiles["date"] = pd.to_datetime(tiles["tile_date"], errors="coerce", utc=True)
    tiles["lat"] = pd.to_numeric(tiles["tile_lat"], errors="coerce")
    tiles["lon"] = pd.to_numeric(tiles["tile_lon"], errors="coerce")
    return tiles.dropna(subset=["date", "lat", "lon"]).copy()


def target_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in METADATA_COLUMNS or col.endswith("_present") or col.endswith("_log1p"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols[:10]


def load_shoreline_paths() -> list[np.ndarray]:
    if not SHORELINE.exists():
        return []
    with SHORELINE.open() as f:
        geo = json.load(f)
    paths: list[np.ndarray] = []
    for feature in geo.get("features", []):
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") == "Polygon":
            rings = coords
        elif geom.get("type") == "MultiPolygon":
            rings = [ring for polygon in coords for ring in polygon]
        else:
            continue
        for ring in rings:
            arr = np.asarray(ring, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                paths.append(arr[:, :2])
    return paths


def all_extent(fish: dict[str, pd.DataFrame], edna: pd.DataFrame, tiles: pd.DataFrame) -> tuple[float, float, float, float]:
    lons = [df["lon"].to_numpy() for df in fish.values()] + [edna["lon"].to_numpy(), tiles["lon"].to_numpy()]
    lats = [df["lat"].to_numpy() for df in fish.values()] + [edna["lat"].to_numpy(), tiles["lat"].to_numpy()]
    lon = np.concatenate(lons)
    lat = np.concatenate(lats)
    x0, x1 = np.nanmin(lon), np.nanmax(lon)
    y0, y1 = np.nanmin(lat), np.nanmax(lat)
    return x0 - 0.45, x1 + 0.45, y0 - 0.35, y1 + 0.35


def make_study_map(fish: dict[str, pd.DataFrame], edna: pd.DataFrame, tiles: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Figure:
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 4.7), constrained_layout=True)
    else:
        fig = ax.figure

    x0, x1, y0, y1 = all_extent(fish, edna, tiles)
    for path in load_shoreline_paths():
        visible = (
            (path[:, 0] >= x0 - 1)
            & (path[:, 0] <= x1 + 1)
            & (path[:, 1] >= y0 - 1)
            & (path[:, 1] <= y1 + 1)
        )
        if visible.any():
            ax.plot(path[:, 0], path[:, 1], color="#8a8a8a", lw=0.45, alpha=0.75, zorder=1)

    ax.scatter(
        tiles["lon"],
        tiles["lat"],
        s=7,
        marker="s",
        color=COLORS["Satellite match"],
        alpha=0.16,
        linewidths=0,
        label="Satellite tile center",
        rasterized=True,
        zorder=2,
    )
    for name, df in fish.items():
        ax.scatter(
            df["lon"],
            df["lat"],
            s=7,
            color=COLORS[name],
            alpha=0.42,
            linewidths=0,
            label=f"{name} fish",
            rasterized=True,
            zorder=3,
        )
    ax.scatter(
        edna["lon"],
        edna["lat"],
        s=18,
        facecolor=COLORS["eDNA"],
        edgecolor="white",
        linewidth=0.25,
        alpha=0.84,
        label="eDNA",
        rasterized=True,
        zorder=4,
    )

    rect = Rectangle((x0 + 0.1, y0 + 0.1), x1 - x0 - 0.2, y1 - y0 - 0.2, fill=False, lw=0.9, color="#222222")
    ax.add_patch(rect)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("A  Study map")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#d9d9d9", lw=0.35)
    ax.legend(loc="lower left", frameon=False, markerscale=1.6, handletextpad=0.2)
    return fig


def monthly_counts(dates: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    start_month = start.tz_convert(None).to_period("M") if start.tzinfo else start.to_period("M")
    end_month = end.tz_convert(None).to_period("M") if end.tzinfo else end.to_period("M")
    month_dates = dates.dt.tz_convert(None) if getattr(dates.dt, "tz", None) is not None else dates
    months = pd.period_range(start=start_month, end=end_month, freq="M")
    counts = month_dates.dt.to_period("M").value_counts().reindex(months, fill_value=0).sort_index()
    return counts


def heatmap_matrix(counts: pd.Series) -> tuple[np.ndarray, list[int]]:
    years = list(range(counts.index[0].year, counts.index[-1].year + 1))
    matrix = np.zeros((len(years), 12), dtype=float)
    for period, value in counts.items():
        matrix[years.index(period.year), period.month - 1] = value
    return matrix, years


def make_time_coverage(fish: dict[str, pd.DataFrame], edna: pd.DataFrame, axes: np.ndarray | None = None) -> plt.Figure:
    fig = None
    if axes is None:
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.2), constrained_layout=True, sharex=True)
    else:
        fig = axes[0].figure

    fish_dates = pd.concat([df["date"] for df in fish.values()], ignore_index=True)
    satellite_dates = []
    for name, df in fish.items():
        if "product_start_utc" in df.columns:
            satellite_dates.append(pd.to_datetime(df["product_start_utc"], errors="coerce", utc=True).dropna())
        elif "tile_date" in df.columns:
            satellite_dates.append(pd.to_datetime(df["tile_date"], errors="coerce", utc=True).dropna())
    satellite_dates = pd.concat(satellite_dates, ignore_index=True)
    start = min(fish_dates.min(), edna["date"].min(), satellite_dates.min())
    end = max(fish_dates.max(), edna["date"].max(), satellite_dates.max())

    series = [
        ("Fish", fish_dates, "magma"),
        ("eDNA", edna["date"], "viridis"),
        ("Satellite", satellite_dates, "cividis"),
    ]
    month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    for ax, (label, dates, cmap) in zip(axes, series):
        counts = monthly_counts(dates, start, end)
        matrix, years = heatmap_matrix(counts)
        positive = matrix[matrix > 0]
        norm = LogNorm(vmin=1, vmax=max(1, positive.max())) if positive.size else None
        im = ax.imshow(np.ma.masked_where(matrix == 0, matrix), aspect="auto", cmap=cmap, norm=norm)
        ax.set_yticks(np.arange(len(years)))
        ax.set_yticklabels(years)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=18)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
        cbar.ax.tick_params(length=0, labelsize=6)
    axes[-1].set_xticks(np.arange(12))
    axes[-1].set_xticklabels(month_labels)
    axes[0].set_title("B  Time coverage by month and year")
    return fig


def make_target_distribution(fish: dict[str, pd.DataFrame], axes: np.ndarray | None = None) -> plt.Figure:
    fig = None
    if axes is None:
        fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.2), constrained_layout=True)
    else:
        fig = axes[0].figure

    rng = np.random.default_rng(12)
    for ax, (name, df) in zip(axes, fish.items()):
        cols = target_columns(df)
        values = [np.log1p(pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy()) for col in cols]
        positions = np.arange(1, len(cols) + 1)
        bp = ax.boxplot(
            values,
            positions=positions,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "lw": 0.8},
            whiskerprops={"color": "#555555", "lw": 0.7},
            capprops={"color": "#555555", "lw": 0.7},
        )
        for patch in bp["boxes"]:
            patch.set(facecolor=COLORS[name], alpha=0.28, edgecolor=COLORS[name], linewidth=0.8)
        for pos, col in zip(positions, cols):
            raw = pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy()
            sample = raw if raw.size <= 600 else rng.choice(raw, size=600, replace=False)
            jitter = rng.normal(0, 0.055, size=sample.size)
            ax.scatter(pos + jitter, np.log1p(sample), s=2.5, color=COLORS[name], alpha=0.16, linewidths=0, rasterized=True)
            positive = raw[raw > 0]
            hotspot = np.percentile(positive, 90) if positive.size else 0
            ax.scatter(pos, np.log1p(hotspot), s=20, color="#d7301f", marker="D", zorder=4)
            prevalence = 100 * positive.size / max(1, raw.size)
            ax.text(pos, ax.get_ylim()[1], f"{prevalence:.0f}%", ha="center", va="bottom", fontsize=6, color="#333333")
        ax.set_xticks(positions)
        ax.set_xticklabels([format_species_label(c) for c in cols], rotation=30, ha="right")
        ax.set_ylabel(f"{name}\nlog1p(count)")
        ax.grid(axis="y", color="#dddddd", lw=0.35)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("C  Fish target distributions, prevalence, and positive-count 90th percentile")
    axes[-1].scatter([], [], s=20, color="#d7301f", marker="D", label="Hotspot threshold")
    axes[-1].legend(loc="upper right", frameon=False)
    return fig


def format_species_label(col: str) -> str:
    label = col.replace("_", " ")
    replacements = {" spp": " spp.", " sp": " sp."}
    for old, new in replacements.items():
        if label.endswith(old):
            label = label[: -len(old)] + new
    return label.title().replace("Spp.", "spp.").replace("Sp.", "sp.")


def make_combined_figure(fish: dict[str, pd.DataFrame], edna: pd.DataFrame, tiles: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(11.0, 9.7), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.06, top=0.97, hspace=0.42, wspace=0.28)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.55], width_ratios=[0.9, 1.1])
    map_ax = fig.add_subplot(gs[0, 0])
    make_study_map(fish, edna, tiles, ax=map_ax)
    time_axes = gs[0, 1].subgridspec(3, 1, hspace=0.08).subplots(sharex=True)
    make_time_coverage(fish, edna, axes=np.asarray(time_axes))
    target_axes = gs[1, :].subgridspec(3, 1, hspace=0.6).subplots()
    make_target_distribution(fish, axes=np.asarray(target_axes))
    return fig


def save_figure(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")


def write_summaries(fish: dict[str, pd.DataFrame], edna: pd.DataFrame, tiles: pd.DataFrame, out_dir: Path) -> list[Path]:
    rows = []
    for name, df in fish.items():
        rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "unique_events": df["fish_event_id"].nunique() if "fish_event_id" in df else len(df),
                "start": df["date"].min().date(),
                "end": df["date"].max().date(),
                "lat_min": df["lat"].min(),
                "lat_max": df["lat"].max(),
                "lon_min": df["lon"].min(),
                "lon_max": df["lon"].max(),
            }
        )
    rows.append(
        {
            "dataset": "eDNA",
            "rows": len(edna),
            "unique_events": len(edna),
            "start": edna["date"].min().date(),
            "end": edna["date"].max().date(),
            "lat_min": edna["lat"].min(),
            "lat_max": edna["lat"].max(),
            "lon_min": edna["lon"].min(),
            "lon_max": edna["lon"].max(),
        }
    )
    rows.append(
        {
            "dataset": "Satellite tile centers",
            "rows": len(tiles),
            "unique_events": len(tiles),
            "start": tiles["date"].min().date(),
            "end": tiles["date"].max().date(),
            "lat_min": tiles["lat"].min(),
            "lat_max": tiles["lat"].max(),
            "lon_min": tiles["lon"].min(),
            "lon_max": tiles["lon"].max(),
        }
    )
    coverage_path = out_dir / "figure_1_coverage_summary.csv"
    pd.DataFrame(rows).to_csv(coverage_path, index=False)

    target_rows = []
    for name, df in fish.items():
        for col in target_columns(df):
            raw = pd.to_numeric(df[col], errors="coerce").fillna(0)
            positive = raw[raw > 0]
            target_rows.append(
                {
                    "dataset": name,
                    "target": col,
                    "n": len(raw),
                    "prevalence": len(positive) / max(1, len(raw)),
                    "mean_count": raw.mean(),
                    "median_count": raw.median(),
                    "positive_p90_hotspot_threshold": positive.quantile(0.9) if len(positive) else 0,
                    "max_count": raw.max(),
                }
            )
    target_path = out_dir / "figure_1_target_summary.csv"
    pd.DataFrame(target_rows).to_csv(target_path, index=False)
    return [coverage_path, target_path]


if __name__ == "__main__":
    main()
