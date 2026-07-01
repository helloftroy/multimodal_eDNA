#!/usr/bin/env python3
"""Plot eDNA Granite embedding PC correlations with measured physiochemistry."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


REPO = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_CANDIDATES = [
    REPO / "eDNA_processing" / "edna_physchem_granite_embeddings_bundle.zip",
    REPO
    / "eDNA_processing"
    / "model_runs"
    / "granite_edna_physchem_embedding_exports"
    / "edna_physchem_granite_embeddings_bundle.zip",
]
DEFAULT_BUNDLE = next((path for path in DEFAULT_BUNDLE_CANDIDATES if path.exists()), DEFAULT_BUNDLE_CANDIDATES[0])
DEFAULT_OUT_DIR = REPO / "eDNA_processing" / "visuals" / "granite_physchem_heatmap"

PHYSCHEM_SPECS = [
    ("Physical", "phys_temp", "Temperature"),
    ("Physical", "phys_sal", "Salinity"),
    ("Physical", "phys_o2_ctd", "O2 CTD"),
    ("Nutrients", "phys_nh4", "NH4"),
    ("Nutrients", "phys_po4", "PO4"),
    ("Nutrients", "phys_no3_no2", "NO3 + NO2"),
    ("Nutrients", "phys_no3", "NO3"),
    ("Nutrients", "phys_no2", "NO2"),
    ("Nutrients", "phys_si", "Silicate"),
    ("Pigments", "phys_chl", "Chlorophyll"),
    ("Pigments", "phys_pheo", "Pheophytin"),
]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_style()

    df, spectrum, summary = read_bundle(args.bundle_zip, args.max_pc)
    df = normalize_physchem_columns(df)
    pc_cols = [f"embedding_PC{i}" for i in range(1, args.max_pc + 1) if f"embedding_PC{i}" in df.columns]
    phys_specs = [(group, col, label) for group, col, label in PHYSCHEM_SPECS if col in df.columns]
    if not pc_cols:
        raise SystemExit(f"No embedding PC columns found in {args.bundle_zip}")
    if not phys_specs:
        raise SystemExit(f"No measured phys_* columns found in {args.bundle_zip}")

    correlations = compute_spearman(df, pc_cols, phys_specs, args.min_n)
    pivot = correlations.pivot(index="pc", columns="label", values="spearman_r")
    n_pivot = correlations.pivot(index="pc", columns="label", values="n")

    augmented_path = args.out_dir / "edna_granite_pc_physchem_augmented.csv"
    stats_path = args.out_dir / "edna_granite_pc_physchem_spearman.csv"
    pivot_path = args.out_dir / "edna_granite_pc_physchem_spearman_pivot.csv"
    n_path = args.out_dir / "edna_granite_pc_physchem_n_pivot.csv"
    summary_path = args.out_dir / "edna_granite_pc_physchem_heatmap_summary.txt"
    heatmap_stem = args.out_dir / "edna_granite_pc_physchem_spearman_heatmap"

    df.to_csv(augmented_path, index=False)
    correlations.to_csv(stats_path, index=False)
    pivot.to_csv(pivot_path)
    n_pivot.to_csv(n_path)
    write_summary(summary_path, df, correlations, phys_specs, pc_cols, spectrum, summary)
    plot_heatmap(pivot, phys_specs, spectrum, heatmap_stem)

    print(f"Rows: {len(df):,}")
    print(f"PCs: {len(pc_cols)}")
    print("Measured physiochemistry variables:")
    for group, col, label in phys_specs:
        n = int(pd.to_numeric(df[col], errors="coerce").notna().sum())
        print(f"  {group}: {label} ({col}), n={n:,}")
    print("Wrote:")
    for path in [augmented_path, stats_path, pivot_path, n_path, summary_path]:
        print(f"  {path}")
    for ext in [".png", ".pdf", ".svg"]:
        print(f"  {heatmap_stem.with_suffix(ext)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-zip", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-pc", type=int, default=20)
    parser.add_argument("--min-n", type=int, default=20)
    return parser.parse_args()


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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def read_bundle(bundle_zip: Path, max_pc: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    if not bundle_zip.exists():
        raise SystemExit(
            "Missing eDNA Granite embedding bundle:\n"
            f"  {bundle_zip}\n\n"
            "Run eDNA_processing/run_extract_granite_edna_physchem_embeddings.sbatch on HPC, "
            "then pull the resulting zip back to this path."
        )
    with zipfile.ZipFile(bundle_zip) as zf:
        metadata = pd.read_csv(zf.open("metadata.csv"))
        scores = pd.read_csv(zf.open("pca_scores.csv"))
        spectrum = pd.read_csv(zf.open("pca_spectrum.csv")) if "pca_spectrum.csv" in zf.namelist() else pd.DataFrame()
        summary = json.load(zf.open("summary.json")) if "summary.json" in zf.namelist() else {}
    pc_cols = [f"embedding_PC{i}" for i in range(1, max_pc + 1) if f"embedding_PC{i}" in scores.columns]
    if len(metadata) != len(scores):
        raise ValueError(f"metadata rows ({len(metadata)}) != PCA score rows ({len(scores)})")
    df = pd.concat([metadata.reset_index(drop=True), scores[pc_cols].reset_index(drop=True)], axis=1)
    return df, spectrum, summary


def normalize_physchem_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for _group, col, _label in PHYSCHEM_SPECS:
        target_col = f"target_{col}"
        if col not in out.columns and target_col in out.columns:
            out[col] = out[target_col]
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def compute_spearman(
    df: pd.DataFrame,
    pc_cols: list[str],
    phys_specs: list[tuple[str, str, str]],
    min_n: int,
) -> pd.DataFrame:
    rows = []
    for pc in pc_cols:
        pc_values = pd.to_numeric(df[pc], errors="coerce")
        pc_idx = int(pc.replace("embedding_PC", ""))
        for group, column, label in phys_specs:
            values = pd.to_numeric(df[column], errors="coerce")
            mask = pc_values.notna() & values.notna()
            if int(mask.sum()) < min_n or pc_values[mask].nunique() < 2 or values[mask].nunique() < 2:
                r, p = np.nan, np.nan
            else:
                r, p = stats.spearmanr(pc_values[mask], values[mask])
            rows.append(
                {
                    "pc": pc_idx,
                    "pc_column": pc,
                    "group": group,
                    "variable": column,
                    "label": label,
                    "n": int(mask.sum()),
                    "spearman_r": float(r) if np.isfinite(r) else np.nan,
                    "p_value": float(p) if np.isfinite(p) else np.nan,
                    "abs_spearman_r": abs(float(r)) if np.isfinite(r) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot_heatmap(
    pivot: pd.DataFrame,
    phys_specs: list[tuple[str, str, str]],
    spectrum: pd.DataFrame,
    stem: Path,
) -> None:
    labels = [label for _, _, label in phys_specs if label in pivot.columns]
    matrix = pivot.reindex(columns=labels).to_numpy(dtype=float)
    y_labels = pc_axis_labels(list(pivot.index), spectrum)

    fig_width = max(7.2, 0.46 * len(labels) + 1.8)
    fig_height = max(5.0, 0.25 * len(pivot.index) + 1.65)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Measured physiochemical variable")
    ax.set_ylabel("eDNA Granite embedding principal component")
    ax.set_title("eDNA Granite embedding PCs vs measured physiochemistry", pad=20)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    add_group_bands(ax, phys_specs, labels)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.015)
    cbar.set_label("Spearman r")

    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(stem.with_suffix(ext), bbox_inches="tight")
    plt.close(fig)


def pc_axis_labels(pcs: list[int], spectrum: pd.DataFrame) -> list[str]:
    if spectrum.empty or "pc" not in spectrum.columns or "explained_variance_ratio" not in spectrum.columns:
        return [f"PC{int(pc)}" for pc in pcs]
    variance = {
        int(row.pc): float(row.explained_variance_ratio) * 100.0
        for row in spectrum.itertuples(index=False)
        if pd.notna(row.pc) and pd.notna(row.explained_variance_ratio)
    }
    return [f"PC{int(pc)} ({variance[int(pc)]:.1f}%)" if int(pc) in variance else f"PC{int(pc)}" for pc in pcs]


def add_group_bands(ax: plt.Axes, phys_specs: list[tuple[str, str, str]], labels: list[str]) -> None:
    groups = []
    current_group = None
    start = 0
    for group, _col, label in phys_specs:
        if label not in labels:
            continue
        label_idx = labels.index(label)
        if current_group is None:
            current_group = group
            start = label_idx
        elif group != current_group:
            groups.append((current_group, start, label_idx - 1))
            current_group = group
            start = label_idx
    if current_group is not None:
        groups.append((current_group, start, len(labels) - 1))
    for group, start, end in groups:
        ax.plot([start - 0.5, end + 0.5], [-0.9, -0.9], color="#222222", lw=0.7, clip_on=False)
        ax.text((start + end) / 2, -1.35, group, ha="center", va="top", fontsize=6.5, clip_on=False)


def write_summary(
    path: Path,
    df: pd.DataFrame,
    correlations: pd.DataFrame,
    phys_specs: list[tuple[str, str, str]],
    pc_cols: list[str],
    spectrum: pd.DataFrame,
    bundle_summary: dict[str, object],
) -> None:
    with path.open("w") as f:
        f.write(f"Rows: {len(df)}\n")
        if bundle_summary.get("manifest_csv"):
            f.write(f"Manifest: {bundle_summary['manifest_csv']}\n")
        f.write(f"PC columns: {', '.join(pc_cols)}\n")
        if not spectrum.empty:
            f.write("Explained variance:\n")
            for row in spectrum.head(len(pc_cols)).itertuples(index=False):
                f.write(
                    f"  - PC{int(row.pc)}: {float(row.explained_variance_ratio) * 100:.2f}% "
                    f"(cumulative {float(row.cumulative_explained_variance_ratio) * 100:.2f}%)\n"
                )
        f.write("Measured physiochemistry included:\n")
        for group, col, label in phys_specs:
            n = int(pd.to_numeric(df[col], errors="coerce").notna().sum())
            f.write(f"  - {group}: {label} ({col}), n={n}\n")
        f.write("\nTop absolute Spearman correlations:\n")
        top = correlations.dropna(subset=["abs_spearman_r"]).sort_values("abs_spearman_r", ascending=False).head(30)
        for _, row in top.iterrows():
            f.write(
                f"  PC{int(row['pc'])} x {row['label']}: "
                f"r={row['spearman_r']:.3f}, n={int(row['n'])}, p={row['p_value']:.3g}\n"
            )


if __name__ == "__main__":
    main()
