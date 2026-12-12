#!/usr/bin/env python3
"""Cluster-bootstrap CIs on out-of-fold metrics + paired differences between feature sets.

Resamples whole groups (event dates for the 'random' eDNA scheme, rows for the 'random'
fish scheme, spatial blocks for block schemes) with replacement; no retraining.
Fish: mean presence AUPRC/AUROC over species. eDNA: mean R^2 over NMF components.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

import spatial_block_sensitivity as sbs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "outputs")
    p.add_argument("--part", choices=["fish", "edna"], required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--block-km", type=float, default=12.6)
    p.add_argument("--fish-manifest", type=Path, default=sbs.FISH_MANIFEST)
    return p.parse_args()


def group_labels(part, scheme, key, block_km):
    """key: DataFrame with lat/lon (+ event_date for eDNA) per row."""
    if scheme.startswith("block"):
        return sbs.block_ids(key.lat.values, key.lon.values, block_km)
    return key.event_date.values if part == "edna" else np.arange(len(key)).astype(str)


def boot(metric_fn, frames, groups, n_boot, seed):
    """frames: dict model -> list of (y, p) arrays aligned to groups. Returns point + draws per model."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    point = {m: np.nanmean([metric_fn(y, p) for y, p in v]) for m, v in frames.items()}
    draws = {m: np.empty(n_boot) for m in frames}
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        for m, v in frames.items():
            vals = []
            for y, p in v:
                yy, pp = y[idx], p[idx]
                ok = ~(np.isnan(yy) | np.isnan(pp))
                vals.append(metric_fn(yy[ok], pp[ok]) if ok.sum() > 2 and len(np.unique(yy[ok])) > 1 else np.nan)
            draws[m][b] = np.nanmean(vals)
    return point, draws


def summarize(rows, label, point, draws, pairs):
    for m in point:
        lo, hi = np.nanpercentile(draws[m], [2.5, 97.5])
        rows.append(dict(label, comparison=m, estimate=point[m], ci_lo=lo, ci_hi=hi))
    for a, b in pairs:
        d = draws[b] - draws[a]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        rows.append(dict(label, comparison=f"{b} - {a}", estimate=point[b] - point[a], ci_lo=lo, ci_hi=hi,
                         p_boot_le0=float(np.mean(d <= 0))))


def main():
    args = parse_args()
    oof = pd.read_csv(args.out_dir / f"{args.part}_oof_predictions.csv.gz")
    rows = []
    if args.part == "fish":
        man = pd.read_csv(args.fish_manifest)
        key = pd.DataFrame(dict(lat=man.fish_lat, lon=man.fish_lon))
        for scheme, sub in oof.groupby("scheme"):
            groups = group_labels("fish", scheme, key, args.block_km)
            frames = {}
            for model, s2 in sub.groupby("model"):
                frames[model] = [(t.sort_values("row").observed.values, t.sort_values("row").oof_pred.values)
                                 for _, t in s2.groupby("target")]
            for name, fn in [("presence_auprc", average_precision_score), ("presence_auroc", roc_auc_score)]:
                point, draws = boot(fn, frames, groups, args.n_boot, args.seed)
                summarize(rows, dict(part="fish", scheme=scheme, metric=name), point, draws,
                          [("metadata_only", "metadata_plus_granite")])
    else:
        for (analysis, scheme), sub in oof.groupby(["analysis", "scheme"]):
            cfg, df, *_ = sbs.load_edna_rows(sbs.EDNA_RUNS[analysis])
            key = pd.DataFrame(dict(lat=df.lat, lon=df.lon, event_date=df.event_date))
            groups_all = group_labels("edna", scheme, key, args.block_km)
            # paired comparison on Granite-matched rows
            gr = sub[sub.model.str.endswith("graniterows")]
            mask = None
            frames = {}
            for model, s2 in gr.groupby("model"):
                fr = []
                for _, t in s2.groupby("target"):
                    t = t.reset_index(drop=True)
                    keep = t.fold.values >= 0
                    mask = keep
                    fr.append((t.observed.values[keep], t.oof_pred.values[keep]))
                frames[model] = fr
            point, draws = boot(r2_score, frames, groups_all[mask], args.n_boot, args.seed)
            summarize(rows, dict(part="edna", analysis=analysis, scheme=scheme, metric="mean_r2"), point, draws,
                      [("metadata_only_graniterows", "metadata_plus_granite_graniterows")])
            al = sub[sub.model == "metadata_only_allrows"]
            frames = {"metadata_only_allrows": [(t.observed.values, t.oof_pred.values) for _, t in al.groupby("target")]}
            point, draws = boot(r2_score, frames, groups_all, args.n_boot, args.seed)
            summarize(rows, dict(part="edna", analysis=analysis, scheme=scheme, metric="mean_r2"), point, draws, [])
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / f"{args.part}_bootstrap_cis.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
