#!/usr/bin/env python3
"""Rebuild the manuscript figures (v2): one file per figure, lettered panels, shared style.

Outputs PNGs to figures/Manuscript_v2/. Figure 2 is built by fish/make_granite_embedding_figure.py
(panels a/b swapped there); Figure 1 and the Figure 3 schematic are unchanged.

    ~/miniforge3/bin/python3 figures/make_manuscript_figures_v2.py [fig4 fig5 fig6 fig7 fig8 fig9 supp]
"""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, PathPatch, Wedge

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parent
sys.path.insert(0, str(REPO / "fish"))
sys.path.insert(0, str(REPO / "eDNA_processing"))

import paper_figure_style as pfs  # noqa: E402

OUT_DIR = REPO / "figures" / "Manuscript_v2"
SHORELINE = REPO / "Florida_Shoreline_1to12000_Scale_Polygon.geojson"
EDNA = PROJECT / "eDNA_data_sources" / "processed"
COMBINED_ZIP = REPO / "fish" / "model_runs" / "prediction_map_artifact_exports" / "combined_no_ecology_prediction_map_artifacts.zip"
GF04_ZIP = REPO / "fish" / "model_runs" / "prediction_map_artifact_exports" / "gf_04_metadata_only_catboost_no_ecology_prediction_map_artifacts.zip"

NMF_NAMES = {
    "16s_k7": {
        "NMF1": "Synechococcus-SAR11 surface core",
        "NMF2": "Prochlorococcus offshore",
        "NMF3": "Cyanobacteria-Rhodobacter mixed",
        "NMF4": "Phytoplankton-associated productive",
        "NMF5": "SAR11-AEGEAN oligotrophic",
        "NMF6": "Picochlorum-SAR324 subsurface-influenced",
        "NMF7": "Cyanobacteria-Flavobacteria productive",
    },
    "18s_k8_seed23": {
        "NMF1": "Paracalanus-Oithona zooplankton",
        "NMF2": "Picoeukaryote-copepod mixed",
        "NMF3": "Dinoflagellate-copepod",
        "NMF4": "Productive protist mixed",
        "NMF5": "Picochlorophyte-Karenia",
        "NMF6": "Copepod-diatom grazer",
        "NMF7": "Temora-Oikopleura zooplankton",
        "NMF8": "Clausocalanus-Bathycoccus offshore copepod",
    },
}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]


# ----------------------------------------------------------------------------- shared helpers
def style() -> None:
    pfs.set_style()
    mpl.rcParams.update({"savefig.dpi": 450, "axes.spines.top": False, "axes.spines.right": False})


def save(fig: plt.Figure, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {path}")
    return path


def panel_letter(fig: plt.Figure, ax: plt.Axes, letter: str, dx: float = -0.02, dy: float = 0.01,
                 y: float | None = None) -> None:
    """Bold lowercase letter at the top-left corner of the axes' tight bbox (y may be pinned)."""
    fig.canvas.draw()
    bbox = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bbox.x0 + dx, (bbox.y1 + dy) if y is None else y, letter, fontsize=10, fontweight="bold",
             ha="left", va="bottom")


def degree_axes(ax: plt.Axes, left: bool, bottom: bool, step: float = 1.0) -> None:
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(step))
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(step))
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°W")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°N")
    ax.tick_params(labelleft=left, labelbottom=bottom, labelsize=6)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(pfs.RULE)


_LAND = None


def add_land(ax: plt.Axes) -> None:
    global _LAND
    if _LAND is None:
        _LAND = pfs.load_land_path(SHORELINE)
    if _LAND is not None:
        ax.add_patch(PathPatch(_LAND, facecolor=pfs.LAND, edgecolor=pfs.LAND_EDGE, linewidth=0.3, zorder=5))


def grid_image(ax: plt.Axes, df: pd.DataFrame, value: str, **kw):
    """pcolormesh of a regular lat/lon grid stored long-form."""
    piv = df.pivot_table(index="lat", columns="lon", values=value, aggfunc="first")
    lons = piv.columns.to_numpy(float)
    lats = piv.index.to_numpy(float)
    dx = np.median(np.diff(lons)) if len(lons) > 1 else 0.05
    dy = np.median(np.diff(lats)) if len(lats) > 1 else 0.05
    xe = np.r_[lons - dx / 2, lons[-1] + dx / 2]
    ye = np.r_[lats - dy / 2, lats[-1] + dy / 2]
    return ax.pcolormesh(xe, ye, np.ma.masked_invalid(piv.to_numpy(float)), shading="flat", rasterized=True, zorder=2, **kw)


def map_extent(ax: plt.Axes, lon0, lon1, lat0, lat1) -> None:
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))


def thin_colorbar(fig, mappable, cax, label, ticks=None, ticklabels=None, orientation="vertical"):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation)
    if ticks is not None:
        cb.set_ticks(ticks, labels=ticklabels)
    cb.set_label(label, fontsize=6.5, color=pfs.INK_SECONDARY, labelpad=2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=6)
    return cb


def repel_labels(ax: plt.Axes, xs, ys, labels, fontsize=5.8, sizes=None) -> None:
    """Greedy label placement around each point (rings of increasing radius, leader line when moved far)."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72
    pts = ax.transData.transform(np.c_[xs, ys])
    radii = np.sqrt(np.asarray(sizes if sizes is not None else np.full(len(xs), 20.0))) / 2 * px_per_pt
    axbox = ax.get_window_extent(renderer)
    placed: list = []
    angles = [0, 180, 30, -30, 150, -150, 60, -60, 120, -120, 90, -90]
    order = np.argsort(-radii)  # big points first
    for i in order:
        best, best_cost = None, np.inf
        for ring, gap in enumerate([3, 9, 16, 24, 34, 46]):
            for ang in angles:
                r = (radii[i] + gap)
                dx, dy = r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)) * 0.8
                ha = "left" if dx > 1 else "right" if dx < -1 else "center"
                t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx / px_per_pt, dy / px_per_pt),
                                textcoords="offset points", ha=ha, va="center", fontsize=fontsize,
                                color=pfs.INK_SECONDARY, zorder=6)
                bb = t.get_window_extent(renderer).expanded(1.04, 1.12)
                cost = sum(max(0, min(bb.x1, p.x1) - max(bb.x0, p.x0)) * max(0, min(bb.y1, p.y1) - max(bb.y0, p.y0))
                           for p in placed)
                for j, ((qx, qy), rr) in enumerate(zip(pts, radii)):
                    ox = max(0, min(bb.x1, qx + rr) - max(bb.x0, qx - rr))
                    oy = max(0, min(bb.y1, qy + rr) - max(bb.y0, qy - rr))
                    cost += ox * oy * (0.5 if j == i else 1.0)
                if not (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1):
                    cost += 1e6
                cost += ring * 5
                if cost < best_cost:
                    if best is not None:
                        best[0].remove()
                    best, best_cost = (t, ring, dx, dy), cost
                else:
                    t.remove()
                if best_cost <= ring * 5:
                    break
            if best_cost <= ring * 5:
                break
        t, ring, dx, dy = best
        if ring >= 1:
            t.remove()
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx / px_per_pt, dy / px_per_pt), textcoords="offset points",
                            ha="left" if dx > 1 else "right" if dx < -1 else "center", va="center", fontsize=fontsize,
                            color=pfs.INK_SECONDARY, zorder=6,
                            arrowprops=dict(arrowstyle="-", lw=0.4, color=pfs.INK_MUTED, shrinkA=1,
                                            shrinkB=radii[i] / px_per_pt))
        placed.append(t.get_window_extent(renderer))


# ----------------------------------------------------------------------------- Figure 4
def fig4() -> None:
    import plot_predictability_ecology_panels as pe

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(COMBINED_ZIP) as z:
        z.extract("inputs/catboost_granite_housekeeping_target_summary.csv", tmp)
        z.extract("inputs/combined_top10_granite_manifest.csv", tmp)
        summary = pd.read_csv(Path(tmp) / "inputs/catboost_granite_housekeeping_target_summary.csv")
        ecology = pe.load_species_ecology(Path(tmp) / "inputs/combined_top10_granite_manifest.csv")
    run = summary[summary.run_name == "04_metadata_only_catboost_no_ecology"]
    df = pe.add_habitat(pe.prepare_run_dataframe(run, ecology, "test"), pe.load_habitat(pe.DEFAULT_HABITAT_CSV))

    surveys = [k for k in pe.SURVEY_ORDER if k in set(df.survey_key)]
    fig, axes = plt.subplots(len(surveys), 2, figsize=(7.2, 2.95 * len(surveys)), gridspec_kw={"hspace": 0.42, "wspace": 0.28})
    counts = df["max_observed_count"].astype(float)
    lc = np.log10(counts.clip(lower=1))
    lo, hi = lc.min(), lc.max()

    def size_of(c):
        return 18 + 160 * (np.log10(max(c, 1)) - lo) / (hi - lo if hi > lo else 1)

    panels = []
    for r, key in enumerate(surveys):
        sub = df[df.survey_key == key].reset_index(drop=True)
        for c, (xcol, ycol, xl, yl) in enumerate([
            ("prevalence", "test_presence_auprc", "Presence prevalence", "Presence AUPRC"),
            ("test_hotspot_prevalence_present_only", "test_hotspot_auprc_present_only",
             "Hotspot prevalence (present only)", "Hotspot AUPRC"),
        ]):
            ax = axes[r, c]
            x = sub[xcol].astype(float).to_numpy()
            y = sub[ycol].astype(float).to_numpy()
            s = np.array([size_of(v) for v in sub["max_observed_count"]])
            lo_ax = max(0.0, min(x.min(), y.min()) - 0.06)
            hi_ax = min(1.0, max(x.max(), y.max()) + 0.06)
            ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.7, color=pfs.INK_MUTED, zorder=1)
            ax.scatter(x, y, s=s, c=sub["habitat_color"], edgecolors="white", linewidths=0.8, zorder=3, alpha=0.95)
            xr = x.max() - x.min()
            yr = y.max() - y.min()
            ax.set_xlim(x.min() - 0.28 * xr - 0.01, x.max() + 0.32 * xr + 0.01)
            ax.set_ylim(max(0, y.min() - 0.18 * yr - 0.02), min(1.0, y.max() + 0.12 * yr + 0.02))
            ax.grid(color="#eeeeea", lw=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
            panels.append((ax, x, y, sub["habitat_label"].tolist(), s))
    # chance-line annotation once
    for ax, x, y, labels, s in panels:
        repel_labels(ax, x, y, labels, sizes=s)

    groups = [g for g in pe.HABITAT_COLORS if g in set(df.habitat_group)]
    hab = [Line2D([0], [0], marker="o", ls="", markersize=6, markerfacecolor=pe.HABITAT_COLORS[g],
                  markeredgecolor="white", label=g) for g in groups]
    ref = [10, 100, 1000]
    sz = [Line2D([0], [0], marker="o", ls="", markersize=np.sqrt(size_of(v)), markerfacecolor="#c9c8c2",
                 markeredgecolor="white", label=f"{v:,}") for v in ref]
    l1 = fig.legend(handles=hab, title="Habitat", loc="upper center", bbox_to_anchor=(0.37, 0.045), ncol=3,
                    frameon=False, fontsize=6.3, title_fontsize=6.5, columnspacing=1.0, handletextpad=0.3)
    fig.add_artist(l1)
    fig.legend(handles=sz, title="Maximum count", loc="upper center", bbox_to_anchor=(0.86, 0.045), ncol=3,
               frameon=False, fontsize=6.3, title_fontsize=6.5, columnspacing=0.9, handletextpad=0.2)
    for (ax, letter), key in zip(zip(axes.ravel(), "abcdef"), [k for k in surveys for _ in range(2)]):
        panel_letter(fig, ax, letter)
        ax.text(0.0, 1.03, pe.SURVEY_LABELS.get(key, key), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7, color=pfs.INK)
    save(fig, "Figure 4")


# ----------------------------------------------------------------------------- Figure 5
class MultiCrm:
    """Sample depth from several CRM tiles (Vol 3 east of -84°, Vol 4 west of it)."""

    def __init__(self, paths, sampler_cls):
        self.samplers = [sampler_cls(p) for p in paths if Path(p).exists()]

    def sample(self, lat, lon):
        for s in self.samplers:
            v = s.sample(lat, lon)
            if np.isfinite(v):
                return v
        return float("nan")


def fig5(target: str = "Halichoeres_sp") -> None:
    import argparse
    import plot_gf_04_prediction_maps as gm
    import catboost as cb

    gm.CrmSampler_orig = gm.CrmSampler
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(GF04_ZIP) as z:
            z.extractall(tmp)
        run_dir = Path(tmp) / "run"
        config = gm.read_json(run_dir / "config.json")
        manifest = pd.read_csv(gm.DEFAULT_MANIFEST)
        args = argparse.Namespace(bbox=None, padding_deg=0.15, grid_step=0.05, shoreline_geojson=SHORELINE,
                                  crm_nc=None, candidate_shore_segments=4096, min_depth_m=1.0, max_shore_km=250.0)
        orig = gm.CrmSampler
        gm.CrmSampler = lambda _p: MultiCrm([REPO / "crm_vol3_2023.nc", REPO / "crm_vol4_2023.nc"], orig)
        try:
            grid = gm.build_prediction_grid(args, config, manifest, "gf")
        finally:
            gm.CrmSampler = orig
        X = gm.build_feature_matrix(grid, config)
        model = cb.CatBoostClassifier()
        model.load_model(run_dir / target / f"{target}_bin_classifier.cbm")
        probs = gm.expand_probs(model.classes_, model.predict_proba(X))
    grid = grid.copy()
    grid["lat"] = grid["fish_lat"].round(6)
    grid["lon"] = grid["fish_lon"].round(6)
    grid["presence"] = 1 - probs[:, 0]
    grid["hotspot"] = probs[:, 2]
    grid.to_csv(OUT_DIR / f"figure5_{target}_seasonal_grid_predictions.csv", index=False)

    lon0, lon1 = grid.lon.min() - 0.05, grid.lon.max() + 0.05
    lat0, lat1 = grid.lat.min() - 0.05, grid.lat.max() + 0.05
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.06, hspace=0.12)
    rows = [("presence", "Presence probability", mpl.colormaps["viridis"]),
            ("hotspot", "Hotspot probability", mpl.colormaps["magma_r"].resampled(256))]
    first_axes = []
    for r, (col, label, cmap) in enumerate(rows):
        vmax = float(np.nanpercentile(grid[col], 99.5))
        norm = mpl.colors.Normalize(0, vmax)
        for c, season in enumerate(SEASON_ORDER):
            ax = fig.add_subplot(gs[r, c])
            m = grid_image(ax, grid[grid.season == season], col, cmap=cmap, norm=norm)
            add_land(ax)
            map_extent(ax, lon0, lon1, lat0, lat1)
            degree_axes(ax, left=c == 0, bottom=r == 1)
            if r == 0:
                ax.set_title(season, fontsize=7.5, color=pfs.INK, pad=3)
            if c == 0:
                first_axes.append(ax)
        thin_colorbar(fig, m, fig.add_subplot(gs[r, 4]), label)
    for ax, letter in zip(first_axes, "ab"):
        panel_letter(fig, ax, letter)
    save(fig, "Figure 5")


# ----------------------------------------------------------------------------- Figure 6
def fig6() -> None:
    import plot_curated_nmf_marker_dotplot as dp

    specs = [
        ("16s_k7", EDNA / "hellinger_nmf_exports" / "16s_hellinger_nmf_k7_components.csv",
         PROJECT / "eDNA_data_sources" / "seusmbon_P01to41_16S_taxonomy.tsv"),
        ("18s_k8_seed23", EDNA / "hellinger_nmf_seed_sensitivity" / "seed_23" / "18s_hellinger_nmf_k8_components.csv",
         PROJECT / "eDNA_data_sources" / "seusmbon_P01to41_18S_taxonomy.tsv"),
    ]
    data = []
    for preset, comp, tax in specs:
        key = preset.replace("_seed23", "")
        names = dp.NMF_NAMES[key]
        rows = dp.compute_marker_rows(dp.read_components(comp), dp.read_taxonomy(tax), names, dp.CURATED_MARKERS[key])
        data.append((key, names, rows))

    n_markers = [len(dp.ordered_unique(r["marker"] for r in rows)) for _, _, rows in data]
    fig = plt.figure(figsize=(7.4, 0.15 * max(n_markers) + 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[7, 8], wspace=0.95)
    all_guilds = []
    axes = []
    for i, (key, names, rows) in enumerate(data):
        ax = fig.add_subplot(gs[0, i])
        axes.append(ax)
        comps = list(names)
        markers = dp.ordered_unique(str(r["marker"]) for r in rows)
        ypos = {m: len(markers) - k - 1 for k, m in enumerate(markers)}
        for r in rows:
            if not r["curated_for_component"]:
                continue
            v = float(r["normalized_weight"])
            ax.scatter(comps.index(r["component"]), ypos[r["marker"]], s=6 + 70 * np.sqrt(max(v, 0)),
                       color=dp.GUILD_COLORS.get(r["guild"], "#777777"), edgecolors="white", linewidths=0.5, zorder=3)
            if r["guild"] not in all_guilds:
                all_guilds.append(r["guild"])
        ax.set_xticks(range(len(comps)))
        ax.set_xticklabels([f"{c}  " + "\n".join(textwrap.wrap(names[c], 22)) for c in comps], rotation=50,
                           ha="right", rotation_mode="anchor", fontsize=5.8)
        ax.set_yticks(range(len(markers)))
        ax.set_yticklabels(list(reversed(markers)), fontsize=6)
        ax.set_xlim(-0.6, len(comps) - 0.4)
        ax.set_ylim(-0.7, len(markers) - 0.3)
        ax.grid(color="#efefeb", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.text(0.5, 1.01, "16S (bacteria and plastids)" if i == 0 else "18S (eukaryotes)", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color=pfs.INK)
    guild_h = [Line2D([0], [0], marker="o", ls="", markersize=5, markerfacecolor=dp.GUILD_COLORS.get(g, "#777"),
                      markeredgecolor="white", label=dp.GUILD_LABELS.get(g, g)) for g in all_guilds]
    size_h = [Line2D([0], [0], marker="o", ls="", markersize=np.sqrt(6 + 70 * np.sqrt(v)), markerfacecolor="#c9c8c2",
                     markeredgecolor="white", label=lab) for v, lab in [(0.1, "0.1"), (0.5, "0.5"), (1.0, "1.0")]]
    l1 = fig.legend(handles=guild_h, title="Ecological guild", loc="upper left", bbox_to_anchor=(0.9, 0.88),
                    frameon=False, fontsize=6, title_fontsize=6.5, handletextpad=0.2, labelspacing=0.35)
    fig.add_artist(l1)
    fig.legend(handles=size_h, title="Loading (scaled to\nmarker maximum)", loc="upper left",
               bbox_to_anchor=(0.9, 0.3), frameon=False, fontsize=6, title_fontsize=6.5, handletextpad=0.3)
    for ax, letter in zip(axes, "ab"):
        panel_letter(fig, ax, letter)
    save(fig, "Figure 6")


# ----------------------------------------------------------------------------- Figure 8
FAMILY_COLORS = {"Metadata": "#2a78d6", "Physicochemistry": "#8a8983", "Granite": "#eb6834", "Ocean colour class": "#1baf7a"}


def block_family(block: str) -> str:
    if "granite" in block:
        return "Granite"
    if block.startswith("metadata"):
        return "Metadata"
    if block.startswith("physchem"):
        return "Physicochemistry"
    if block in {"owt", "seascape", "owt_plus_seascape"}:
        return "Ocean colour class"
    if block == "olci_raw_pooled":
        return "Ocean colour class"
    return "Metadata"


def fig8() -> None:
    import plot_all_feature_type_nmf_overview_paper as ov
    import plot_granite_predictability_blue_barplot_paper as gb

    best = pd.read_csv(gb.DEFAULT_INPUT)
    summary = pd.read_csv(ov.DEFAULT_SUMMARY)

    fig = plt.figure(figsize=(7.2, 8.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.28)
    top = outer[0].subgridspec(1, 2, wspace=1.25)
    granite_vals = pd.to_numeric(best[best.feature_block == "granite"].test_r2, errors="coerce")
    xmin = min(-0.32, granite_vals.min() - 0.05)
    xmax = max(0.65, granite_vals.max() + 0.06)
    axes_ab = []
    for i, analysis in enumerate(["16s_k7", "18s_k8_seed23"]):
        ax = fig.add_subplot(top[0, i])
        axes_ab.append(ax)
        sub = gb.granite_rows(best, analysis).iloc[::-1]
        y = np.arange(len(sub))
        vals = sub.test_r2.astype(float).to_numpy()
        ax.barh(y, vals, height=0.66, color=np.where(vals >= 0, "#2a78d6", "#9fb8d8"), zorder=2)
        ax.axvline(0, color=pfs.INK_SECONDARY, lw=0.6, zorder=3)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015 if v >= 0 else 0.015, yi, f"{v:.2f}", va="center", ha="left", fontsize=6,
                    color=pfs.INK_SECONDARY)
        names = NMF_NAMES[analysis]
        ax.set_yticks(y)
        ax.set_yticklabels([f"{t}  " + "\n".join(textwrap.wrap(names[t], 24)) for t in sub.target], fontsize=6.2)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        ax.grid(axis="x", color="#eeeeea", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Test R² (Granite embeddings only)")
        ax.text(0.5, 1.02, "16S components" if i == 0 else "18S components", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color=pfs.INK)

    # c: Cleveland dot plot of mean test R² per feature set, 16S vs 18S
    axc = fig.add_subplot(outer[1])
    blocks = [b for b in ov.BLOCK_ORDER if b in set(summary.feature_block)]
    fam_order = ["Metadata", "Physicochemistry", "Granite", "Ocean colour class"]
    blocks = sorted(blocks, key=lambda b: (fam_order.index(block_family(b)), ov.BLOCK_ORDER.index(b)))
    piv = summary.pivot_table(index="feature_block", columns="analysis", values="mean_test_r2")
    ypos = []
    y = 0.0
    prev = None
    for b in blocks:
        if prev is not None and block_family(b) != prev:
            y += 0.7
        ypos.append(y)
        y += 1
        prev = block_family(b)
    ypos = np.max(ypos) - np.array(ypos)
    for yi, b in zip(ypos, blocks):
        v16, v18 = piv.loc[b, "16s_k7"], piv.loc[b, "18s_k8_seed23"]
        col = FAMILY_COLORS[block_family(b)]
        axc.plot([min(v16, v18), max(v16, v18)], [yi, yi], color="#d6d5cf", lw=1.4, zorder=1)
        axc.scatter([v16], [yi], s=34, marker="o", color=col, edgecolors="white", linewidths=0.6, zorder=3)
        axc.scatter([v18], [yi], s=34, marker="o", facecolors="white", edgecolors=col, linewidths=1.2, zorder=3)
    axc.set_yticks(ypos)
    axc.set_yticklabels([ov.BLOCK_LABELS[b].replace("\n", " ") for b in blocks], fontsize=6.3)
    axc.tick_params(axis="y", length=0)
    axc.set_xlim(0, 0.82)
    axc.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    axc.grid(axis="x", color="#eeeeea", lw=0.5)
    axc.set_axisbelow(True)
    axc.spines["left"].set_visible(False)
    axc.set_xlabel("Mean test R² across NMF components")
    for b, ytick in zip(blocks, axc.get_yticklabels()):
        ytick.set_color(pfs.INK)
    # family brackets on the right
    for fam in fam_order:
        ys = [yi for yi, b in zip(ypos, blocks) if block_family(b) == fam]
        if ys:
            axc.text(1.025, np.mean(ys), fam, transform=axc.get_yaxis_transform(), ha="left", va="center",
                     fontsize=6.5, color=FAMILY_COLORS[fam], fontweight="bold")
            axc.plot([1.01, 1.01], [min(ys) - 0.3, max(ys) + 0.3], transform=axc.get_yaxis_transform(),
                     color=FAMILY_COLORS[fam], lw=1.2, clip_on=False)
    leg = [Line2D([0], [0], marker="o", ls="", markersize=5, markerfacecolor=pfs.INK_SECONDARY,
                  markeredgecolor="white", label="16S"),
           Line2D([0], [0], marker="o", ls="", markersize=5, markerfacecolor="white",
                  markeredgecolor=pfs.INK_SECONDARY, markeredgewidth=1.1, label="18S")]
    axc.legend(handles=leg, loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.2, ncol=2)
    for ax, letter in zip([*axes_ab, axc], "abc"):
        panel_letter(fig, ax, letter)
    save(fig, "Figure 8")


# ----------------------------------------------------------------------------- Figure 7 (CV protocols)
CV_DIR = REPO / "sensitivity" / "outputs" / "nmf_feature_block_cv"
CV_FILES = {"16s_k7": ("16s", "16s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7"),
            "18s_k8_seed23": ("18s", "18s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7_NMF8")}
PROTOCOLS = [("event_date", "Event-date CV"), ("cruise", "Cruise hold-out CV"), ("block12.6km", "Spatial-block CV (12.6 km)")]
PROTOCOL_STYLE = {"event_date": dict(marker="o", color="#f2a47c", hollow=False),
                  "cruise": dict(marker="D", color="#9c3d12", hollow=False),
                  "block12.6km": dict(marker="s", color="#eb6834", hollow=False)}
SLOPE_SETS = [("metadata_no_gear", "Metadata", "#2a78d6", "-"), ("physchem_all", "Physico-\nchemistry", "#8a8983", "-"),
              ("granite", "Granite only", "#eb6834", "-"), ("owt", "OWT", "#1baf7a", "-"),
              ("seascape", "Seascape", "#1baf7a", (0, (3, 2)))]


def cv_table(analysis: str) -> pd.DataFrame:
    """Pooled out-of-fold R² (mean of 3 repeats) per target × block × protocol, plus the original single split."""
    assay, stem = CV_FILES[analysis]
    s = pd.concat([pd.read_csv(CV_DIR / f"{stem}_summary.csv"), pd.read_csv(CV_DIR / f"{stem}_cruise_summary.csv")])
    s = s.rename(columns={"block": "feature_block", "pooled_r2": "r2"})[["target", "feature_block", "scheme", "r2"]]
    orig = pd.read_csv(EDNA / "catboost_nmf_feature_block_runs" / "best_model_per_nmf" / "catboost_nmf_all_model_best_by_feature.csv")
    orig = orig[orig.assay == assay][["target", "feature_block", "test_r2"]].rename(columns={"test_r2": "r2"}).assign(scheme="single")
    return pd.concat([s, orig])


CLUSTER_CV = REPO / "sensitivity" / "cluster_nmf_cv" / "outputs"
PUB_K = {"16s_k7": ("16s", 7), "18s_k8_seed23": ("18s", 8)}
GRANITE_GAIN = [("16s_k7", "NMF2"), ("18s_k8_seed23", "NMF3")]  # communities where metadata+Granite > metadata


def fig7() -> None:
    """a/b: Granite-only R² per component (spatial-block CV, published k7/k8; cluster run).
    c: mean R² per single-source feature set across the three CV schemes (16S filled, 18S open).
       Metadata and Granite from the cluster run; physicochemistry, OWT, seascape from the local feature-block CV.
    d: the two communities where adding Granite to metadata improves prediction (paired bootstrap CIs)."""
    bar_scheme = "block12.6km"
    comp = pd.read_csv(CLUSTER_CV / "components_by_k_bootstrap.csv")
    summ = pd.read_csv(CLUSTER_CV / "summary_by_k.csv")
    tabs = {a: cv_table(a) for a in CV_FILES}
    fig = plt.figure(figsize=(7.2, 9.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.28)
    top = outer[0].subgridspec(1, 2, wspace=1.3)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.62)
    right = bottom[0, 1].subgridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.75)
    pub = {a: comp[(comp.assay == PUB_K[a][0]) & (comp.k == PUB_K[a][1])] for a in CV_FILES}
    gr = pd.concat([d[d.scheme == bar_scheme] for d in pub.values()]).granite
    xmax = max(0.7, gr.max() + 0.08)
    axes_ab = []
    for i, analysis in enumerate(CV_FILES):
        ax = fig.add_subplot(top[0, i]); axes_ab.append(ax)
        g = pub[analysis][pub[analysis].scheme == bar_scheme].set_index("target").granite
        g = g.loc[sorted(g.index, key=lambda c: int(c[3:]))]
        y = np.arange(len(g))[::-1]
        gain = {t for a, t in GRANITE_GAIN if a == analysis}
        ax.barh(y, g.values, height=0.66, color=["#1c5cab" if t in gain else "#2a78d6" for t in g.index], zorder=2)
        for yi, v in zip(y, g.values):
            ax.text(v + 0.012, yi, f"{v:.2f}", va="center", ha="left", fontsize=6, color=pfs.INK_SECONDARY)
        names = NMF_NAMES[analysis]
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}  " + "\n".join(textwrap.wrap(names[c], 24)) for c in g.index], fontsize=6.2)
        for lab, t in zip(ax.get_yticklabels(), g.index):
            if t in gain:
                lab.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        ax.grid(axis="x", color="#eeeeea", lw=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("R², Granite embeddings only")
        ax.text(0.5, 1.02, ("16S" if i == 0 else "18S") + " components, spatial-block CV", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color=pfs.INK)

    # c: feature-set means across CV schemes, 16S filled vs 18S open
    axc = fig.add_subplot(bottom[0, 0])
    def mean_r2(analysis, blk, key):
        if blk in ("metadata_no_gear", "granite"):
            a, k = PUB_K[analysis]
            col = "metadata" if blk == "metadata_no_gear" else "granite"
            return float(summ[(summ.assay == a) & (summ.k == k) & (summ.scheme == key)][col].iloc[0])
        t = tabs[analysis]
        return float(t[(t.feature_block == blk) & (t.scheme == key)].r2.mean())
    sets = [("metadata_no_gear", "Metadata", "#2a78d6"), ("physchem_all", "Physicochemistry", "#8a8983"),
            ("granite", "Granite only", "#eb6834"), ("owt", "OWT", "#1baf7a"), ("seascape", "Seascape", "#1baf7a")]
    proto_short = {"event_date": "Event-date", "cruise": "Cruise", "block12.6km": "Spatial block"}
    ypos, labels, y, groups = [], [], 0.0, []
    for blk, name, col in sets:
        ys = []
        for key, _ in PROTOCOLS:
            v16, v18 = mean_r2("16s_k7", blk, key), mean_r2("18s_k8_seed23", blk, key)
            axc.plot([min(v16, v18), max(v16, v18)], [-y, -y], color="#d6d5cf", lw=1.3, zorder=1)
            axc.scatter([v16], [-y], s=24, color=col, edgecolors="white", linewidths=0.5, zorder=3)
            axc.scatter([v18], [-y], s=24, facecolors="white", edgecolors=col, linewidths=1.1, zorder=3)
            ypos.append(-y); labels.append(proto_short[key]); ys.append(-y)
            y += 1
        groups.append((name, col, ys))
        y += 0.6
    axc.set_yticks(ypos)
    axc.set_yticklabels(labels, fontsize=6)
    axc.tick_params(axis="y", length=0)
    axc.set_ylim(min(ypos) - 0.7, 0.9)
    axc.set_xlim(0, 0.8)
    axc.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    axc.grid(axis="x", color="#eeeeea", lw=0.5)
    axc.set_axisbelow(True)
    axc.spines["left"].set_visible(False)
    axc.set_xlabel("Mean R² across NMF components")
    for name, col, ys in groups:
        axc.plot([1.02, 1.02], [min(ys) - 0.3, max(ys) + 0.3], transform=axc.get_yaxis_transform(), color=col, lw=1.2, clip_on=False)
        axc.text(1.04, np.mean(ys), name.replace("Physicochemistry", "Physico-\nchemistry"), transform=axc.get_yaxis_transform(),
                 ha="left", va="center", fontsize=6.3, color=col, fontweight="bold")
    leg = [Line2D([0], [0], marker="o", ls="", markersize=4.5, markerfacecolor=pfs.INK_SECONDARY, markeredgecolor="white", label="16S"),
           Line2D([0], [0], marker="o", ls="", markersize=4.5, markerfacecolor="white", markeredgecolor=pfs.INK_SECONDARY,
                  markeredgewidth=1.0, label="18S")]
    axc.legend(handles=leg, loc="upper left", frameon=False, fontsize=6.3, handletextpad=0.2, ncol=2, borderaxespad=0.1)

    # d: metadata vs metadata + Granite for the two Granite-gain communities
    axd = fig.add_subplot(right[0, 0])
    ypos, labels, y, groups = [], [], 0.0, []
    for analysis, t in GRANITE_GAIN:
        d = pub[analysis].set_index(["target", "scheme"])
        ys = []
        for key, _ in PROTOCOLS:
            r = d.loc[(t, key)]
            sig = r.mdG_minus_md_lo > 0
            axd.annotate("", xy=(r.metadata_plus_granite, -y), xytext=(r.metadata, -y),
                         arrowprops=dict(arrowstyle="-|>", lw=1.1, mutation_scale=7,
                                         color="#eb6834"), zorder=2)
            axd.scatter([r.metadata], [-y], s=26, color="#2a78d6", edgecolors="white", linewidths=0.5, zorder=3)
            axd.scatter([r.metadata_plus_granite], [-y], s=26, color="#eb6834",
                        edgecolors="white", linewidths=0.5, zorder=3)
            axd.text(0.995, -y, f"Δ {r.mdG_minus_md:+.3f}",
                     transform=axd.get_yaxis_transform(), ha="right", va="center", fontsize=5.8,
                     color=pfs.INK if sig else pfs.INK_MUTED, fontweight="bold" if sig else "normal")
            ypos.append(-y); labels.append(proto_short[key]); ys.append(-y)
            y += 1
        groups.append((analysis, t, ys))
        y += 0.9
    axd.set_yticks(ypos)
    axd.set_yticklabels(labels, fontsize=6)
    axd.tick_params(axis="y", length=0)
    axd.set_ylim(min(ypos) - 0.7, 0.9)
    axd.set_xlim(0.38, 0.95)
    axd.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    axd.grid(axis="x", color="#eeeeea", lw=0.5)
    axd.set_axisbelow(True)
    axd.spines["left"].set_visible(False)
    axd.set_xlabel("R² (component)")
    for analysis, t, ys in groups:
        title = ("16S " if analysis.startswith("16") else "18S ") + t + ": " + NMF_NAMES[analysis][t]
        axd.text(0.0, max(ys) + 0.62, title, transform=axd.get_yaxis_transform(), ha="left", va="bottom",
                 fontsize=6.3, color=pfs.INK, fontweight="bold")
    # e: mean R² over components as k decreases (spatial-block CV); Granite only vs metadata
    axe = fig.add_subplot(right[1, 0])
    sb = summ[summ.scheme == bar_scheme]
    for a, ls, mk, lab in [("16s", "-", "o", "16S"), ("18s", (0, (3, 2)), "s", "18S")]:
        g = sb[sb.assay == a].sort_values("k")
        for col, c in [("metadata", "#2a78d6"), ("granite", "#eb6834")]:
            axe.plot(g.k, g[col], color=c, ls=ls, lw=1.3, marker=mk, markersize=3.2, markeredgecolor="white",
                     markeredgewidth=0.4, zorder=3)
    axe.set_xlim(8.4, 2.6)  # k decreasing to the right
    axe.set_xticks(range(3, 9))
    axe.set_ylim(0.3, 0.72)
    axe.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    axe.grid(axis="y", color="#eeeeea", lw=0.5)
    axe.set_axisbelow(True)
    axe.set_xlabel("Number of NMF components (k)")
    axe.set_ylabel("Mean R², spatial-block CV", fontsize=6.3)
    # one legend shared by d and e (blue = metadata; orange = with Granite: d metadata + Granite, e Granite only)
    leg = [Line2D([0], [0], color="#2a78d6", ls="", marker="o", markersize=4.5, markeredgecolor="white", label="Metadata"),
           Line2D([0], [0], color=pfs.INK_SECONDARY, lw=1.1, marker="o", markersize=3, label="16S"),
           Line2D([0], [0], color="#eb6834", ls="", marker="o", markersize=4.5, markeredgecolor="white",
                  label="Metadata + Granite (d) / Granite only (e)"),
           Line2D([0], [0], color=pfs.INK_SECONDARY, lw=1.1, ls=(0, (3, 2)), marker="s", markersize=3, label="18S")]
    axe.legend(handles=leg, loc="lower left", bbox_to_anchor=(-0.02, 1.05), frameon=False, fontsize=5.8, ncol=2,
               handlelength=1.6, handletextpad=0.3, columnspacing=0.9, borderaxespad=0)
    for ax, letter in zip([*axes_ab, axc, axd, axe], "abcde"):
        panel_letter(fig, ax, letter)
    save(fig, "Figure 7")


# ----------------------------------------------------------------------------- Figure 9
BEST_COLORS = {"metadata": "#2a78d6", "metadata + physchem": "#8a8983", "metadata + Granite": "#eb6834",
               "metadata + OWT/seascape": "#1baf7a"}


SEASCAPE_SHORT = {3: "Tropical/subtropical transition", 13: "Subtropical gyre, mesoscale", 15: "Tropical seas",
                  21: "Warm, blooms, high nutrients", 27: "Hypersaline eutrophic"}


def owt_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list(
        "owt", ["#08306b", "#2171b5", "#4fb3c8", "#8fd19e", "#d9cf6a", "#b07a2a", "#5a3410"])


def fig9() -> None:
    import plot_best_catboost_model_per_nmf_paper as bm

    pred = pd.read_csv(EDNA / "nmf_bbox_predictions" / "18s_nmf_bbox_seasonal_predictions.csv")
    ddir = EDNA / "nmf_bbox_predictions_metadata_only_component_maps" / "owt_seascape_2020_nn120"
    sea = pd.read_csv(ddir / "2020_seasonal_modal_seascape_grid.csv")
    owt = pd.read_csv(ddir / "2020_seasonal_nearest_owt_grid.csv")
    matched = pd.read_csv(REPO / "fish" / "visuals" / "granite_embeddings" / "gf_granite_embedding_pcs_seascape_matched.csv")
    sea_names = dict(zip(matched.dropna(subset=["seascape_class"]).seascape_class.astype(int),
                         matched.dropna(subset=["seascape_class"]).seascape_label))
    for df in (pred, sea, owt):
        df["lat"] = df["lat"].round(6)
        df["lon"] = df["lon"].round(6)

    fig = plt.figure(figsize=(6.4, 11.2))
    outer = fig.add_gridspec(4, 1, height_ratios=[0.8, 1, 1, 1], hspace=0.2)
    top = outer[0].subgridspec(1, 2, wspace=0.12, width_ratios=[7, 8])

    # a/b best model per component
    best_df = pd.read_csv(bm.DEFAULT_WINNERS)
    axes_ab = []
    for i, analysis in enumerate(["16s_k7", "18s_k8_seed23"]):
        ax = fig.add_subplot(top[0, i], sharey=axes_ab[0] if axes_ab else None)
        axes_ab.append(ax)
        sub = bm.sort_components(best_df[best_df.analysis == analysis])
        x = np.arange(len(sub))
        vals = sub.test_r2.astype(float).to_numpy()
        fams = [bm.FAMILY_LABELS.get(f, "metadata") for f in sub.feature_family]
        ax.bar(x, vals, width=0.7, color=[BEST_COLORS.get(f, "#8a8983") for f in fams], zorder=2)
        for xi, v, blk, lab in zip(x, vals, sub.feature_block, sub.feature_label):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color=pfs.INK_SECONDARY)
            short = bm.short_feature_label(str(blk), str(lab))
            if v > 0.3:
                ax.text(xi, 0.025, short, rotation=90, ha="center", va="bottom", fontsize=5.2, color="white", zorder=3)
            else:
                ax.text(xi, v + 0.09, short, rotation=90, ha="center", va="bottom", fontsize=5.2, color=pfs.INK_SECONDARY)
        ax.set_xticks(x)
        ax.set_xticklabels(list(sub.target), fontsize=6.2)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        ax.grid(axis="y", color="#eeeeea", lw=0.5)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Best test R²")
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.5, 1.02, "16S components" if i == 0 else "18S components", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7, color=pfs.INK)
    leg = [Patch(facecolor=c, label=k) for k, c in BEST_COLORS.items()]
    axes_ab[0].legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, 1.09), ncol=4, frameon=False, fontsize=6,
                      handlelength=1, handleheight=0.8, columnspacing=1.2, borderaxespad=0)

    lon0, lon1 = pred.lon.min() - 0.04, pred.lon.max() + 0.04
    lat0, lat1 = pred.lat.min() - 0.04, pred.lat.max() + 0.04

    def map_row(spec, row_idx, draw, cbar_draw):
        gs = spec.subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.07], wspace=0.06)
        axs = []
        m = None
        for c, season in enumerate(SEASON_ORDER):
            ax = fig.add_subplot(gs[0, c])
            m = draw(ax, season)
            add_land(ax)
            map_extent(ax, lon0, lon1, lat0, lat1)
            degree_axes(ax, left=c == 0, bottom=row_idx == 3)
            if row_idx == 1:
                ax.set_title(season, fontsize=7.5, color=pfs.INK, pad=3)
            axs.append(ax)
        cbar_draw(m, fig.add_subplot(gs[0, 4]))
        return axs

    # c: Karenia component fraction
    vmax = float(np.nanpercentile(pred.NMF5_fraction * 100, 99.5))
    norm_c = mpl.colors.Normalize(0, vmax)
    pc = pred.assign(pct=pred.NMF5_fraction * 100)
    axs_c = map_row(outer[1], 1, lambda ax, s: grid_image(ax, pc[pc.season == s], "pct", cmap="viridis", norm=norm_c),
                    lambda m, cax: thin_colorbar(fig, m, cax, "Predicted 18S NMF5\n(Picochlorophyte-Karenia, %)"))

    # d: seascape classes (nominal)
    sea["seascape_class"] = pd.to_numeric(sea.seascape_class, errors="coerce")  # 'missing' -> blank
    owt["owt_class"] = pd.to_numeric(owt.owt_class, errors="coerce")
    classes = sorted(int(c) for c in sea.seascape_class.dropna().unique())
    sea_cols = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e0b000", "#d14d8b", "#6aa6a6"][: len(classes)]
    cmap_s = mpl.colors.ListedColormap(sea_cols)
    norm_s = mpl.colors.BoundaryNorm(np.arange(len(classes) + 1) - 0.5, len(classes))
    sea["class_idx"] = sea.seascape_class.map({c: i for i, c in enumerate(classes)})

    def sea_cb(m, cax):
        thin_colorbar(fig, m, cax, "Seascape class", ticks=list(range(len(classes))),
                      ticklabels=[f"{c}: {SEASCAPE_SHORT.get(c, sea_names.get(c, ''))}" for c in classes])

    axs_d = map_row(outer[2], 2, lambda ax, s: grid_image(ax, sea[sea.season == s], "class_idx", cmap=cmap_s, norm=norm_s),
                    sea_cb)

    # e: optical water type (ordered: clear blue -> green/turbid)
    norm_o = mpl.colors.Normalize(1, 23)
    axs_e = map_row(outer[3], 3, lambda ax, s: grid_image(ax, owt[owt.season == s], "owt_class", cmap=owt_cmap(), norm=norm_o),
                    lambda m, cax: thin_colorbar(fig, m, cax, "Optical water type\n(1 clear blue → 23 green/turbid)",
                                                 ticks=[1, 5, 10, 15, 20, 23]))
    y_ab = axes_ab[0].get_position().y1 + 0.028
    for ax, letter in zip([axes_ab[0], axes_ab[1]], "ab"):
        panel_letter(fig, ax, letter, y=y_ab)
    for ax, letter in zip([axs_c[0], axs_d[0], axs_e[0]], "cde"):
        panel_letter(fig, ax, letter, dy=-0.004)
    save(fig, "Figure 9")


def _best_category(block: str) -> str:
    if "granite" in block:
        return "metadata + Granite"
    if "owt" in block or "seascape" in block:
        return "metadata + OWT/seascape"
    if "physchem" in block:
        return "metadata + physchem"
    return "metadata"


def _best_rows(df: pd.DataFrame, analysis: str) -> pd.DataFrame:
    sub = df[df.analysis == analysis].copy()
    sub["test_r2"] = pd.to_numeric(sub.test_r2, errors="coerce")
    sub = sub.sort_values("test_r2", ascending=False).drop_duplicates("target")
    sub["_o"] = sub.target.str.replace("NMF", "").astype(int)
    return sub.sort_values("_o")


# ----------------------------------------------------------------------------- Supplemental
def supp() -> None:
    specs = [("16s_k7", EDNA / "hellinger_nmf_exports" / "16s_hellinger_nmf_k7_scores.csv",
              EDNA / "hellinger_nmf_exports" / "16s_replicate_averaged_metadata.csv"),
             ("18s_k8_seed23", EDNA / "hellinger_nmf_seed_sensitivity" / "seed_23" / "18s_hellinger_nmf_k8_scores.csv",
              EDNA / "hellinger_nmf_exports" / "18s_replicate_averaged_metadata.csv")]
    season_of = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                 6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    fig = plt.figure(figsize=(7.2, 11.4))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1, 0.42], hspace=0.16, wspace=0.08)
    tab = plt.get_cmap("tab10")
    tops = []
    for col, (analysis, scores_csv, meta_csv) in enumerate(specs):
        names = NMF_NAMES[analysis]
        comps = list(names)
        d = pd.read_csv(scores_csv).merge(pd.read_csv(meta_csv)[["group_id", "lat", "lon", "eventDateZulu"]], on="group_id")
        d["season"] = pd.to_datetime(d.eventDateZulu, utc=True, errors="coerce").dt.month.map(season_of)
        d = d.dropna(subset=["season", "lat", "lon"])
        tot = d[comps].clip(lower=0).sum(1)
        for c in comps:
            d[c] = d[c].clip(lower=0) / tot
        d["site_lat"] = d.lat.round(2)
        d["site_lon"] = d.lon.round(2)
        site = d.groupby(["season", "site_lat", "site_lon"])[comps].mean().reset_index()
        n_samples = d.groupby("season").size()
        lon0, lon1, lat0, lat1 = -85.3, -79.9, 24.2, 28.3
        colors = [tab(i) for i in range(len(comps))]
        for r, season in enumerate(SEASON_ORDER):
            ax = fig.add_subplot(gs[r, col])
            add_land(ax)
            map_extent(ax, lon0, lon1, lat0, lat1)
            degree_axes(ax, left=col == 0, bottom=r == 3)
            rad = 0.075
            for row in site[site.season == season].itertuples(index=False):
                fr = np.array([getattr(row, k) for k in comps], float)
                fr = np.where(np.isfinite(fr), fr, 0)
                if fr.sum() <= 0:
                    continue
                fr = fr / fr.sum()
                sx = 1 / np.cos(np.radians(row.site_lat))
                tr = mpl.transforms.Affine2D().scale(sx, 1).translate(row.site_lon * (1 - sx), 0) + ax.transData
                theta = 90.0
                for colr, f in zip(colors, fr):
                    if f <= 0.005:
                        continue
                    w = Wedge((row.site_lon, row.site_lat), rad, theta, theta + 360 * f, facecolor=colr, edgecolor="none", zorder=6)
                    w.set_transform(tr)
                    ax.add_patch(w)
                    theta += 360 * f
                ring = Circle((row.site_lon, row.site_lat), rad, facecolor="none", edgecolor="white", lw=0.4, zorder=7)
                ring.set_transform(tr)
                ax.add_patch(ring)
            ax.text(0.02, 0.03, f"{season}\nn = {int(n_samples.get(season, 0))} samples", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=6.5, color=pfs.INK)
            if r == 0:
                tops.append(ax)
                ax.set_title("16S communities" if col == 0 else "18S communities", fontsize=7.5, color=pfs.INK, pad=3)
        lax = fig.add_subplot(gs[4, col])
        lax.axis("off")
        lax.legend(handles=[Patch(facecolor=colors[i], label=f"{k}: {names[k]}") for i, k in enumerate(comps)],
                   loc="upper left", ncol=1, frameon=False, fontsize=6, handlelength=1, handleheight=0.8, borderaxespad=0)
    for ax, letter in zip(tops, "ab"):
        panel_letter(fig, ax, letter)
    save(fig, "Supplemental Figure")


def supp4(scheme: str = "block12.6km") -> None:
    """Supplemental Figure 4: where Granite-only predicts NMF composition well or poorly.
    Per-sample RMSE across components of out-of-fold Granite-only predictions (cluster CV, published 16S k7 /
    18S k8; predictions averaged over the 3 repeats), mean per site and season. Every sample is held out once."""
    season_of = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                 6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    meta = {"16s_k7": EDNA / "hellinger_nmf_exports" / "16s_replicate_averaged_metadata.csv",
            "18s_k8_seed23": EDNA / "hellinger_nmf_exports" / "18s_replicate_averaged_metadata.csv"}
    fig = plt.figure(figsize=(7.2, 10.6))
    gs = fig.add_gridspec(5, 2, height_ratios=[1, 1, 1, 1, 0.09], hspace=0.14, wspace=0.08)
    lon0, lon1, lat0, lat1 = -85.3, -79.9, 24.2, 28.3
    cmap = plt.get_cmap("YlOrRd")
    tops, out_rows = [], []
    for col, analysis in enumerate(CV_FILES):
        a, k = PUB_K[analysis]
        o = pd.read_csv(CLUSTER_CV / f"{a}_k{k}_{scheme}_oof.csv.gz")
        o = o[o.feature_set == "granite"]
        o = o.groupby(["group_id", "target"]).agg(obs=("observed", "first"), pred=("oof_pred", "mean")).reset_index()
        o["sq"] = (o.obs - o.pred) ** 2
        e = o.groupby("group_id").sq.mean().pow(0.5).rename("rmse").reset_index()
        e = e.merge(pd.read_csv(meta[analysis])[["group_id", "lat", "lon", "eventDateZulu"]], on="group_id", how="left")
        e["season"] = pd.to_datetime(e.eventDateZulu, utc=True, errors="coerce").dt.month.map(season_of)
        e = e.dropna(subset=["season", "lat", "lon"])
        e["assay"] = a
        out_rows.append(e)
        e["site_lat"], e["site_lon"] = e.lat.round(2), e.lon.round(2)
        site = e.groupby(["season", "site_lat", "site_lon"]).agg(rmse=("rmse", "mean"), n=("rmse", "size")).reset_index()
        vmin, vmax = (float(np.nanquantile(e.rmse, q)) for q in (0.05, 0.95))
        norm = mpl.colors.Normalize(vmin, vmax)  # 5th–95th percentile, values beyond are clipped to the ends
        for r, season in enumerate(SEASON_ORDER):
            ax = fig.add_subplot(gs[r, col])
            add_land(ax)
            map_extent(ax, lon0, lon1, lat0, lat1)
            degree_axes(ax, left=col == 0, bottom=r == 3)
            sub = site[site.season == season].sort_values("rmse")
            ax.scatter(sub.site_lon, sub.site_lat, c=sub.rmse, cmap=cmap, norm=norm, s=6 + 5 * np.sqrt(sub.n),
                       edgecolors="white", linewidths=0.3, zorder=6)
            n = int((e.season == season).sum())
            ax.text(0.02, 0.03, f"{season}\nn = {n} samples", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=6.5, color=pfs.INK)
            if r == 0:
                tops.append(ax)
                ax.set_title("16S communities (k = 7)" if col == 0 else "18S communities (k = 8)", fontsize=7.5,
                             color=pfs.INK, pad=3)
        cax = fig.add_subplot(gs[4, col])
        pos = cax.get_position()
        cax.set_position([pos.x0 + pos.width * 0.15, pos.y0 + pos.height * 0.35, pos.width * 0.7, pos.height * 0.4])
        thin_colorbar(fig, mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax,
                      "Per-sample RMSE across components, Granite only", orientation="horizontal")
    pd.concat(out_rows).to_csv(OUT_DIR / "supplemental_figure4_granite_oof_sample_errors.csv", index=False)
    for ax, letter in zip(tops, "ab"):
        panel_letter(fig, ax, letter)
    save(fig, "Supplemental Figure 4")


FIGS = {"fig4": fig4, "fig7": fig7, "fig5": fig5, "fig6": fig6, "fig8": fig8, "fig9": fig9, "supp": supp, "supp4": supp4}

if __name__ == "__main__":
    style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
