#!/usr/bin/env python3
"""Granite-only vs metadata-only on the same 5-fold CV folds (pooled out-of-fold predictions).

Cluster bootstrap (event dates / rows for the original-style split; 12.6 km blocks for the spatial
split). Fish: mean presence AUPRC over species, plus the chance level (mean prevalence).
eDNA: mean R² over NMF components on the 1,118 Granite-matched rows (R² = 0 is the chance level).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score

import bootstrap_oof as bo
import spatial_block_sensitivity as sbs

OUT = Path(__file__).parent / "outputs"
N_BOOT = 2000


def frames_for(sub, key="row"):
    out = {}
    for model, s2 in sub.groupby("model"):
        out[model] = [(t.sort_values(key).observed.values, t.sort_values(key).oof_pred.values) for _, t in s2.groupby("target")]
    return out


def summarize(rows, label, point, draws, pairs):
    for m in point:
        lo, hi = np.nanpercentile(draws[m], [2.5, 97.5])
        rows.append(dict(label, comparison=m, estimate=point[m], ci_lo=lo, ci_hi=hi))
    for a, b in pairs:
        d = draws[b] - draws[a]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(label, comparison=f"{b} − {a}", estimate=point[b] - point[a], ci_lo=lo, ci_hi=hi,
                         p_boot_le0=float(np.mean(d <= 0))))


def main():
    rows = []
    # fish
    fish = pd.concat([pd.read_csv(OUT / "fish_oof_predictions.csv.gz"), pd.read_csv(OUT / "fish_granite_only_oof_predictions.csv.gz")])
    man = pd.read_csv(sbs.FISH_MANIFEST)
    key = pd.DataFrame(dict(lat=man.fish_lat, lon=man.fish_lon))
    for scheme, sub in fish.groupby("scheme"):
        groups = bo.group_labels("fish", scheme, key, 12.6)
        fr = frames_for(sub)
        # chance: a constant score gives AUPRC = prevalence
        fr["chance (prevalence)"] = [(y, np.zeros_like(y)) for y, _ in fr["metadata_only"]]
        point, draws = bo.boot(average_precision_score, fr, groups, N_BOOT, 7)
        summarize(rows, dict(part="fish", scheme=scheme, metric="mean presence AUPRC"), point, draws,
                  [("metadata_only", "granite_only"), ("chance (prevalence)", "granite_only"),
                   ("metadata_only", "metadata_plus_granite")])
    # eDNA
    edna = pd.concat([pd.read_csv(OUT / "edna_oof_predictions.csv.gz"), pd.read_csv(OUT / "edna_granite_only_oof_predictions.csv.gz")])
    edna = edna[edna.model.str.endswith("graniterows") & (edna.fold >= 0)]
    for (analysis, scheme), sub in edna.groupby(["analysis", "scheme"]):
        cfg, df, *_ = sbs.load_edna_rows(sbs.EDNA_RUNS[analysis])
        gk = pd.DataFrame(dict(lat=df.lat, lon=df.lon, event_date=df.event_date, group_id=df.group_id))
        ids = sub[sub.model == "metadata_only_graniterows"].groupby("target").get_group(sub.target.iloc[0]).group_id.values
        gk = gk.set_index("group_id").loc[ids].reset_index()
        groups = bo.group_labels("edna", scheme, gk, 12.6)
        fr = {}
        for model, s2 in sub.groupby("model"):
            fr[model] = []
            for _, t in s2.groupby("target"):
                t = t.set_index("group_id").loc[ids]
                fr[model].append((t.observed.values, t.oof_pred.values))
        point, draws = bo.boot(r2_score, fr, groups, N_BOOT, 7)
        summarize(rows, dict(part="edna", analysis=analysis, scheme=scheme, metric="mean R²"), point, draws,
                  [("metadata_only_graniterows", "granite_only_graniterows"),
                   ("metadata_only_graniterows", "metadata_plus_granite_graniterows")])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "granite_only_comparison.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
