#!/usr/bin/env python3
"""Plot fish predictability/ecology panels from housekeeping grid summaries."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
DEFAULT_GRID_DIR = REPO / "fish" / "model_runs" / "catboost_granite_gf_housekeeping_grid"
DEFAULT_MANIFEST = REPO / "fish" / "gf_maxn_top10_granite_manifest.csv"
DEFAULT_OUT_DIR = REPO / "fish" / "visuals" / "predictability_ecology"
DEFAULT_RUN_NAMES = [
    "01_satellite_only_no_ecology",
    "03_metadata_only_granite_no_ecology",
    "04_metadata_only_catboost_no_ecology",
    "05_satellite_plus_catboost_metadata_no_ecology",
]
METRIC_SPECS = [
    ("presence_auroc", "Presence AUROC", "#386cb0"),
    ("presence_auprc", "Presence AUPRC", "#7fc97f"),
    ("hotspot_auprc_present_only", "Hotspot AUPRC", "#f0027f"),
]
METADATA_COLUMNS = {
    "tile_path",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "fish_event_id",
    "fish_time",
    "fish_lat",
    "fish_lon",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "match_day_gap",
    "match_distance_km",
    "LAB",
    "REFERENCE",
}


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with artifact_context(args) as context:
        target_summary = load_target_summary(context.grid_dir)
        ecology = load_species_ecology(context.manifest_csv)
    written = []
    for run_name in args.run_names:
        run_df = target_summary[target_summary["run_name"] == run_name].copy()
        if run_df.empty:
            print(f"Skipping missing run: {run_name}")
            continue
        merged = prepare_run_dataframe(run_df, ecology, args.metric_split)
        if merged.empty:
            print(f"Skipping {run_name}; no plottable species metrics.")
            continue
        stem = args.out_dir / f"{run_name}_predictability_ecology"
        png_path = plot_run(merged, run_name, args.metric_split, stem)
        written.append(png_path)

    if not written:
        raise SystemExit(
            "No figures written. Expected a grid target summary at:\n"
            f"  {args.grid_dir / 'catboost_granite_housekeeping_target_summary.csv'}\n"
            "Copy that folder back from HPC, or rerun the housekeeping grid for the requested runs."
        )
    print("Wrote:")
    for path in written:
        print(f"  {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-dir", type=Path, default=DEFAULT_GRID_DIR)
    parser.add_argument("--artifact-zip", type=Path, help="Optional export zip from run_export_gf_04_prediction_map_artifacts.sbatch.")
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-names", nargs="+", default=DEFAULT_RUN_NAMES)
    parser.add_argument("--metric-split", choices=["test", "val"], default="test")
    return parser.parse_args()


class artifact_context:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.tmp: tempfile.TemporaryDirectory[str] | None = None
        self.grid_dir = args.grid_dir
        self.manifest_csv = args.manifest_csv

    def __enter__(self) -> "artifact_context":
        summary_path = self.grid_dir / "catboost_granite_housekeeping_target_summary.csv"
        if self.args.artifact_zip is None:
            return self
        if not self.args.artifact_zip.exists():
            raise SystemExit(f"Missing artifact zip: {self.args.artifact_zip}")
        self.tmp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(self.args.artifact_zip) as zf:
            zf.extractall(self.tmp.name)
        root = Path(self.tmp.name)
        inputs = root / "inputs"
        extracted_summary = inputs / "catboost_granite_housekeeping_target_summary.csv"
        if not extracted_summary.exists():
            raise SystemExit(f"Artifact zip did not contain inputs/catboost_granite_housekeeping_target_summary.csv: {self.args.artifact_zip}")
        self.grid_dir = inputs
        manifests = sorted(inputs.glob("*manifest*.csv"))
        if manifests:
            self.manifest_csv = manifests[0]
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.tmp is not None:
            self.tmp.cleanup()


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 450,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_target_summary(grid_dir: Path) -> pd.DataFrame:
    summary_path = grid_dir / "catboost_granite_housekeeping_target_summary.csv"
    if summary_path.exists():
        return pd.read_csv(summary_path)
    run_index = grid_dir / "run_index.csv"
    if not run_index.exists():
        raise SystemExit(
            "Missing housekeeping grid outputs. Expected either:\n"
            f"  {summary_path}\n"
            f"  {run_index}"
        )
    rows = []
    for run in pd.read_csv(run_index).to_dict("records"):
        summary_csv = Path(str(run["out_dir"])) / "summary.csv"
        if not summary_csv.is_absolute():
            summary_csv = grid_dir.parent.parent / summary_csv
        if not summary_csv.exists():
            summary_csv = grid_dir / str(run["run_name"]) / "summary.csv"
        if not summary_csv.exists():
            continue
        run_summary = pd.read_csv(summary_csv)
        for key, value in run.items():
            run_summary[key] = value
        rows.append(run_summary)
    if not rows:
        raise SystemExit(f"No per-run summary.csv files found under {grid_dir}")
    return pd.concat(rows, ignore_index=True)


def load_species_ecology(manifest_csv: Path) -> pd.DataFrame:
    if not manifest_csv.exists():
        raise SystemExit(f"Missing manifest CSV: {manifest_csv}")
    manifest = pd.read_csv(manifest_csv)
    species_cols = [
        col for col in manifest.columns if col not in METADATA_COLUMNS and pd.api.types.is_numeric_dtype(manifest[col])
    ]
    rows = []
    for col in species_cols:
        values = pd.to_numeric(manifest[col], errors="coerce")
        available = values.notna()
        rows.append(
            {
                "target": col,
                "prevalence": float((values[available] > 0).mean()) if available.any() else math.nan,
                "max_observed_count": float(values.max(skipna=True)) if available.any() else math.nan,
                "mean_positive_count": float(values[values > 0].mean()) if (values > 0).any() else math.nan,
                "manifest_available_n": int(available.sum()),
            }
        )
    return pd.DataFrame(rows)


def prepare_run_dataframe(run_df: pd.DataFrame, ecology: pd.DataFrame, split: str) -> pd.DataFrame:
    out = run_df.merge(ecology, on="target", how="left")
    for metric, _label, _color in METRIC_SPECS:
        col = f"{split}_{metric}"
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    hotspot_prev_col = f"{split}_hotspot_prevalence_present_only"
    if hotspot_prev_col not in out.columns:
        out[hotspot_prev_col] = np.nan
    out[hotspot_prev_col] = pd.to_numeric(out[hotspot_prev_col], errors="coerce")
    out["prevalence"] = pd.to_numeric(out["prevalence"], errors="coerce")
    out["max_observed_count"] = pd.to_numeric(out["max_observed_count"], errors="coerce")
    y_col = f"{split}_hotspot_auprc_present_only"
    out = out.dropna(subset=["prevalence", y_col]).copy()
    out = out.sort_values(y_col, ascending=True).reset_index(drop=True)
    out["species_label"] = out["target"].map(format_species_label)
    out["rank"] = np.arange(len(out))
    return out


def plot_run(df: pd.DataFrame, run_name: str, split: str, stem: Path) -> Path:
    presence_auprc_col = f"{split}_presence_auprc"
    hotspot_auprc_col = f"{split}_hotspot_auprc_present_only"
    hotspot_prev_col = f"{split}_hotspot_prevalence_present_only"
    fig_height = max(8.6, 4.4 + 0.24 * len(df))
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.8, fig_height),
        gridspec_kw={"height_ratios": [2.0, max(1.25, 0.09 * len(df))], "hspace": 0.24, "wspace": 0.20},
        constrained_layout=True,
    )
    plot_scatter(axes[0, 0], df, x_col="prevalence", x_label="Presence prevalence", y_col=presence_auprc_col, y_label="Presence AUPRC")
    plot_scatter(axes[0, 1], df, x_col=hotspot_prev_col, x_label="Hotspot prevalence", y_col=hotspot_auprc_col, y_label="Hotspot AUPRC", show_size_legend=False)
    plot_metric_bars(axes[1, 0], df, split)
    axes[1, 1].axis("off")
    fig.suptitle(run_name.replace("_", " "), y=1.02, fontsize=11)
    png_path = stem.with_suffix(".png")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_scatter(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    x_label: str,
    y_col: str,
    y_label: str,
    show_size_legend: bool = True,
) -> None:
    counts = df["max_observed_count"].replace([np.inf, -np.inf], np.nan)
    finite_counts = counts[np.isfinite(counts)]
    count_min = float(finite_counts.min()) if not finite_counts.empty else 0.0
    count_max = float(finite_counts.max()) if not finite_counts.empty else 1.0
    sizes = scale_sizes(counts, count_min, count_max)
    ax.scatter(
        df[x_col],
        df[y_col],
        s=sizes,
        c="#4c78a8",
        alpha=0.78,
        edgecolor="white",
        linewidth=0.6,
    )
    for _, row in df.iterrows():
        ax.annotate(row["species_label"], (row[x_col], row[y_col]), xytext=(3, 2), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    set_padded_limits(ax, df[x_col], axis="x", pad=0.05)
    set_padded_limits(ax, df[y_col], axis="y", pad=0.05)
    ax.set_box_aspect(1.0)
    ax.grid(True, color="#d8d8d8", linewidth=0.5, alpha=0.8)
    if show_size_legend:
        add_size_legend(ax, counts, count_min, count_max)


def plot_metric_bars(ax: plt.Axes, df: pd.DataFrame, split: str) -> None:
    y = np.arange(len(df))
    offsets = np.linspace(-0.18, 0.18, len(METRIC_SPECS))
    for offset, (metric, label, color) in zip(offsets, METRIC_SPECS):
        col = f"{split}_{metric}"
        values = pd.to_numeric(df[col], errors="coerce")
        ax.scatter(values, y + offset, s=28, color=color, label=label, zorder=3)
        for x_value, y_value in zip(values, y + offset):
            if np.isfinite(x_value):
                ax.plot([0, x_value], [y_value, y_value], color=color, linewidth=1.5, alpha=0.5, solid_capstyle="round")
    ax.set_yticks(y)
    ax.set_yticklabels(df["species_label"])
    ax.set_xlabel(f"{split.capitalize()} metric value")
    ax.set_xlim(0, 1.02)
    ax.grid(True, axis="x", color="#d8d8d8", linewidth=0.5, alpha=0.8)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.tick_params(axis="y", length=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)


def scale_sizes(values: pd.Series, vmin: float, vmax: float) -> np.ndarray:
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax == vmin:
        return np.full(len(values), 70.0)
    scaled = (values.fillna(vmin) - vmin) / (vmax - vmin)
    return 35.0 + 155.0 * np.sqrt(np.clip(scaled, 0, 1))


def set_padded_limits(ax: plt.Axes, values: pd.Series, axis: str, pad: float) -> None:
    finite = pd.to_numeric(values, errors="coerce")
    finite = finite[np.isfinite(finite)]
    if finite.empty:
        limits = (0.0, 1.0)
    else:
        lo = float(finite.min()) - pad
        hi = float(finite.max()) + pad
        if lo == hi:
            lo -= pad
            hi += pad
        limits = (max(0.0, lo), min(1.0, hi))
    if axis == "x":
        ax.set_xlim(*limits)
    else:
        ax.set_ylim(*limits)


def add_size_legend(ax: plt.Axes, counts: pd.Series, count_min: float, count_max: float) -> None:
    finite = counts[np.isfinite(counts)]
    if finite.empty:
        return
    vals = sorted(set(float(round(np.nanpercentile(finite, q))) for q in [25, 60, 95]))
    handles = [
        ax.scatter([], [], s=scale_sizes(pd.Series([value]), count_min, count_max)[0], color="#4c78a8", alpha=0.55, edgecolor="white")
        for value in vals
    ]
    labels = [f"{int(value):d}" for value in vals]
    ax.legend(handles, labels, title="Max count", loc="upper left", frameon=False, fontsize=6.5, title_fontsize=7)


def format_species_label(name: str) -> str:
    if "__" in name:
        dataset, species = name.split("__", 1)
        return f"{dataset}: {species.replace('_', ' ')}"
    return name.replace("_", " ")


if __name__ == "__main__":
    main()
