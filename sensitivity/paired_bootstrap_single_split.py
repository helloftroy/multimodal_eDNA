#!/usr/bin/env python3
"""Paired cluster bootstrap on the ORIGINAL single held-out test sets (no retraining).

Metadata-only vs metadata+Granite, evaluated on the identical test rows:
  eDNA NMF (feature-block runs, grouped event-date split): mean test R² over components.
  Fish (combined housekeeping runs 04 vs 05, same random split): mean presence AUPRC per program.
Resampling units: the split's groups (eDNA event dates; fish satellite tiles, since rows sharing
a tile share one embedding) and, as a stricter check, 12.6 km spatial blocks.
"""
from __future__ import annotations

import glob
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score

import spatial_block_sensitivity as sbs

N_BOOT = 2000
SEED = 7
P = Path("/Users/hellpark/multimodal_seusmbol")
FB = P / "eDNA_data_sources/processed/catboost_nmf_feature_block_runs"
COMBINED = P / "multimodal_granite/fish/model_runs/prediction_map_artifact_exports/combined_no_ecology_prediction_map_artifacts.zip"
EDNA_RUNS = {
    "16s_k7": ("16s_hellinger_nmf_k7_metadata_no_gear_20260713_121540", "16s_hellinger_nmf_k7_metadata_no_gear_plus_granite_20260708_163901",
               P / "eDNA_data_sources/processed/hellinger_nmf_exports/16s_hellinger_nmf_k7_scores.csv"),
    "18s_k8_seed23": ("18s_hellinger_nmf_k8_metadata_no_gear_20260713_121559", "18s_hellinger_nmf_k8_metadata_no_gear_plus_granite_20260708_164005",
                      P / "eDNA_data_sources/processed/hellinger_nmf_seed_sensitivity/seed_23/18s_hellinger_nmf_k8_scores.csv"),
}
META = P / "eDNA_data_sources/processed/hellinger_nmf_exports/16s_replicate_averaged_metadata.csv"


def boot(stat, groups, n_boot=N_BOOT, seed=SEED):
    """stat(idx) -> (a, b). Returns point a, b, diff and percentile CIs from resampling whole groups."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    a0, b0 = stat(np.arange(len(groups)))
    draws = np.empty((n_boot, 2))
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        draws[i] = stat(idx)
    d = draws[:, 1] - draws[:, 0]
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    return dict(n_groups=len(uniq), metadata=a0, metadata_ci=q(draws[:, 0]), granite=b0, granite_ci=q(draws[:, 1]),
                diff=b0 - a0, diff_ci=q(d), p_diff_ge0=float(np.mean(d >= 0)))


def load_edna(analysis):
    meta_run, gran_run, scores_csv = EDNA_RUNS[analysis]
    scores = pd.read_csv(scores_csv)
    targets = sorted([c for c in scores.columns if c.startswith("NMF")], key=lambda c: int(c[3:]))
    frames = {}
    for name, run in [("metadata", meta_run), ("granite", gran_run)]:
        parts = []
        for t in targets:
            p = pd.read_csv(FB / run / f"{t}_predictions.csv")
            p = p[p.split == "test"].set_index("group_id")
            parts.append(p[["observed", "predicted"]].rename(columns={"observed": f"{t}_obs", "predicted": f"{t}_pred"}))
        frames[name] = pd.concat(parts, axis=1).reset_index()
    m = frames["metadata"].merge(frames["granite"], on="group_id", suffixes=("_m", "_g"))
    assert len(m) == len(frames["metadata"]) == len(frames["granite"]), "test sets differ"
    md = pd.read_csv(META)[["group_id", "eventDateZulu", "lat", "lon"]]
    m = m.merge(md, on="group_id", how="left")
    m["event_date"] = m.eventDateZulu.str[:10]
    return m, targets


def edna_rows():
    out = []
    for analysis in EDNA_RUNS:
        m, targets = load_edna(analysis)

        def stat(idx, m=m, targets=targets):
            a = np.mean([r2_score(m[f"{t}_obs_m"].values[idx], m[f"{t}_pred_m"].values[idx]) for t in targets])
            b = np.mean([r2_score(m[f"{t}_obs_g"].values[idx], m[f"{t}_pred_g"].values[idx]) for t in targets])
            return a, b

        for unit, groups in [("event date (split unit)", m.event_date.values),
                             ("12.6 km block", sbs.block_ids(m.lat, m.lon, 12.6))]:
            out.append(dict(part="eDNA NMF", subset=analysis, metric="mean test R²", n_test=len(m), resample=unit,
                            **boot(stat, groups)))
    return out


def fish_rows():
    z = zipfile.ZipFile(COMBINED)
    man = pd.read_csv(z.open("inputs/combined_top10_granite_manifest.csv"), low_memory=False)
    runs = {"metadata": "runs/04_metadata_only_catboost_no_ecology/", "granite": "runs/05_satellite_plus_catboost_metadata_no_ecology/"}
    targets = sorted({n.split("/")[2] for n in z.namelist() if n.startswith(runs["metadata"]) and n.endswith("/predictions.csv") and "__" in n.split("/")[2]})
    obs, pm, pg = {}, {}, {}
    test_idx = None
    for t in targets:
        a = pd.read_csv(z.open(f"{runs['metadata']}{t}/predictions.csv"))
        b = pd.read_csv(z.open(f"{runs['granite']}{t}/predictions.csv"))
        a = a[a.split == "test"].set_index("row_index")
        b = b[b.split == "test"].set_index("row_index").loc[a.index]
        obs[t] = (pd.to_numeric(a.observed_bin, errors="coerce") > 0).astype(float)
        pm[t], pg[t] = a.prob_presence, b.prob_presence
    out = []
    for prog in ["gf", "crcp", "fwc_fim"]:
        ts = [t for t in targets if t.startswith(prog + "__")]
        rows = sorted(set.union(*[set(obs[t].index) for t in ts]))
        info = man.iloc[rows]
        O = np.full((len(rows), len(ts)), np.nan); A = O.copy(); B = O.copy()
        pos = {r: i for i, r in enumerate(rows)}
        for j, t in enumerate(ts):
            ii = [pos[r] for r in obs[t].index]
            O[ii, j], A[ii, j], B[ii, j] = obs[t].values, pm[t].values, pg[t].values

        def stat(idx, O=O, A=A, B=B):
            va, vb = [], []
            for j in range(O.shape[1]):
                o, a, b = O[idx, j], A[idx, j], B[idx, j]
                ok = ~np.isnan(o)
                if len(np.unique(o[ok])) < 2:
                    continue
                va.append(average_precision_score(o[ok], a[ok])); vb.append(average_precision_score(o[ok], b[ok]))
            return np.mean(va), np.mean(vb)

        for unit, groups in [("satellite tile", info.tile_path.astype(str).values),
                             ("12.6 km block", sbs.block_ids(info.fish_lat, info.fish_lon, 12.6))]:
            out.append(dict(part="Fish presence", subset=prog, metric="mean test AUPRC", n_test=len(rows), resample=unit,
                            **boot(stat, groups)))
    return out


def main():
    rows = edna_rows() + fish_rows()
    df = pd.DataFrame(rows)
    for c in ["metadata_ci", "granite_ci", "diff_ci"]:
        df[c + "_lo"] = df[c].map(lambda x: x[0]); df[c + "_hi"] = df[c].map(lambda x: x[1])
    df = df.drop(columns=["metadata_ci", "granite_ci", "diff_ci"])
    out = Path(__file__).parent / "outputs" / "paired_bootstrap_single_split.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
