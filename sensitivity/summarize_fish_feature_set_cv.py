#!/usr/bin/env python3
"""Summarize fish_feature_set_cv.py outputs (run after copying outputs/fish_feature_set_cv/ back from Morrill).

Per species × scheme: pooled out-of-fold presence AUPRC / AUROC and hotspot AUPRC (present rows only),
each computed per repeat and averaged over the 3 repeats; CV winner by presence AUPRC; best Granite set;
original single-split values (combined runs 01/03/04/05).
Paired cluster bootstrap (2,000 draws; R/AUPRC averaged over repeats per draw):
  per species: winner − best Granite set (presence AUPRC);
  per program: metadata_plus_granite − metadata and granite_only − metadata (mean presence AUPRC).
Resampling unit: satellite tile for the random-row scheme (rows sharing a tile share an embedding),
survey month for year_month, 12.6 km block for the block scheme.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import fish_feature_set_cv as ff

HERE = Path(__file__).parent
IN = HERE / "outputs" / "fish_feature_set_cv"
N_BOOT = 2000
ORIG_RUN = {"granite_only": "01_satellite_only_no_ecology", "metadata_housekeeping": "03_metadata_only_granite_no_ecology",
            "metadata": "04_metadata_only_catboost_no_ecology", "metadata_plus_granite": "05_satellite_plus_catboost_metadata_no_ecology"}


def safe(fn, y, p):
    return fn(y, p) if len(np.unique(y)) == 2 else np.nan


def metrics(t):
    y = (t["count"].values > 0).astype(int)
    pres = 1 - t.p_zero.values
    m = t.obs_bin.values > 0
    hot = (t.obs_bin.values[m] == 2).astype(int)
    given = t.p_hotspot.values[m] / np.clip(pres[m], 1e-8, None)
    return dict(presence_auprc=safe(average_precision_score, y, pres), presence_auroc=safe(roc_auc_score, y, pres),
                hotspot_auprc_present_only=safe(average_precision_score, hot, given), prevalence=y.mean(),
                hotspot_prevalence_present_only=hot.mean() if len(hot) else np.nan)


def load():
    o = pd.concat([pd.read_csv(f) for f in sorted(IN.glob("fish_cv_*.csv.gz"))])
    d = np.load(ff.INPUT_NPZ, allow_pickle=False)
    o["tile"] = d["tile"][o.row.values]
    return o


def boot_units(sub, scheme):
    return sub.tile.values if scheme == "random" else sub.group.astype(str).values


def paired(sub_by_rep_a, sub_by_rep_b, units, seed=7):
    """sub_by_rep_*: list over repeats of (list over species of (y, score)) aligned on the same rows."""
    uniq, inv = np.unique(units, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)

    def stat(idx):
        def val(reps):
            return np.nanmean([np.nanmean([safe(average_precision_score, y[idx], s[idx]) for y, s in sp]) for sp in reps])
        return val(sub_by_rep_a) - val(sub_by_rep_b)

    d0 = stat(np.arange(len(units)))
    d = np.array([stat(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])) for _ in range(N_BOOT)])
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return d0, lo, hi, float(np.mean(d <= 0)), len(uniq)


def aligned(o, scheme, targets, fs):
    """For each repeat: list over targets of (y, presence score), rows sorted by row id."""
    reps = []
    for r, s in o[(o.scheme == scheme) & (o.feature_set == fs) & o.target.isin(targets)].groupby("repeat"):
        reps.append([((t["count"].values > 0).astype(int), 1 - t.p_zero.values)
                     for _, t in s.sort_values("row").groupby("target")])
    return reps


def main():
    o = load()
    per = (o.groupby(["scheme", "repeat", "program", "target", "feature_set"]).apply(lambda t: pd.Series(metrics(t)))
           .reset_index())
    per.to_csv(IN / "fish_cv_per_repeat_metrics.csv", index=False)
    cols = ["presence_auprc", "presence_auroc", "hotspot_auprc_present_only", "prevalence", "hotspot_prevalence_present_only"]
    S = per.groupby(["scheme", "program", "target", "feature_set"])[cols].mean().reset_index()
    sd = per.groupby(["scheme", "program", "target", "feature_set"]).presence_auprc.std().rename("presence_auprc_sd_repeats")
    S = S.merge(sd.reset_index(), on=["scheme", "program", "target", "feature_set"])
    # original single split
    z = zipfile.ZipFile(ff.COMBINED)
    orig = pd.read_csv(z.open("inputs/catboost_granite_housekeeping_target_summary.csv"))
    inv = {v: k for k, v in ORIG_RUN.items()}
    orig = orig[orig.run_name.isin(inv)].assign(feature_set=lambda x: x.run_name.map(inv))
    orig = orig[["target", "feature_set", "test_presence_auprc", "test_hotspot_auprc_present_only"]].rename(
        columns={"test_presence_auprc": "orig_presence_auprc", "test_hotspot_auprc_present_only": "orig_hotspot_auprc"})
    S = S.merge(orig, on=["target", "feature_set"], how="left")
    S.to_csv(IN / "fish_cv_summary.csv", index=False)

    rows = []
    for (scheme, program, target), g in S.groupby(["scheme", "program", "target"]):
        g = g.sort_values("presence_auprc", ascending=False).reset_index(drop=True)
        w = g.iloc[0]; gr = g[g.feature_set.str.contains("granite")].iloc[0]
        og = g.sort_values("orig_presence_auprc", ascending=False).iloc[0]
        rec = dict(scheme=scheme, program=program, target=target, prevalence=w.prevalence,
                   cv_winner=w.feature_set, cv_winner_auprc=w.presence_auprc,
                   runner_up=g.iloc[1].feature_set, runner_up_auprc=g.iloc[1].presence_auprc,
                   best_granite=gr.feature_set, best_granite_auprc=gr.presence_auprc,
                   granite_only_auprc=g[g.feature_set == "granite_only"].presence_auprc.iloc[0],
                   metadata_auprc=g[g.feature_set == "metadata"].presence_auprc.iloc[0],
                   orig_winner=og.feature_set, orig_winner_auprc=og.orig_presence_auprc,
                   orig_granite_only_auprc=g[g.feature_set == "granite_only"].orig_presence_auprc.iloc[0],
                   orig_metadata_auprc=g[g.feature_set == "metadata"].orig_presence_auprc.iloc[0])
        sub = o[(o.scheme == scheme) & (o.target == target) & (o.feature_set == "metadata") & (o.repeat == 0)].sort_values("row")
        a, b = (w.feature_set, gr.feature_set) if w.feature_set != gr.feature_set else (gr.feature_set, g[~g.feature_set.str.contains("granite")].iloc[0].feature_set)
        d0, lo, hi, p, ng = paired(aligned(o, scheme, [target], a), aligned(o, scheme, [target], b), boot_units(sub, scheme))
        rec.update(compared=f"{a} − {b}", diff=d0, diff_ci_lo=lo, diff_ci_hi=hi, p_boot_le0=p, n_units=ng)
        rows.append(rec)
    W = pd.DataFrame(rows)
    W.to_csv(IN / "fish_cv_winners_vs_original.csv", index=False)

    prog_rows = []
    for (scheme, program), g in S.groupby(["scheme", "program"]):
        targets = sorted(g.target.unique())
        sub = o[(o.scheme == scheme) & (o.target == targets[0]) & (o.feature_set == "metadata") & (o.repeat == 0)].sort_values("row")
        means = g.groupby("feature_set")[["presence_auprc", "hotspot_auprc_present_only", "orig_presence_auprc", "orig_hotspot_auprc", "prevalence"]].mean()
        for fs, r in means.iterrows():
            prog_rows.append(dict(scheme=scheme, program=program, comparison=fs, **r.to_dict()))
        for b in ["metadata_plus_granite", "granite_only", "metadata_housekeeping"]:
            d0, lo, hi, p, ng = paired(aligned(o, scheme, targets, b), aligned(o, scheme, targets, "metadata"), boot_units(sub, scheme))
            prog_rows.append(dict(scheme=scheme, program=program, comparison=f"{b} − metadata", presence_auprc=d0,
                                  ci_lo=lo, ci_hi=hi, p_boot_le0=p, n_units=ng))
    P = pd.DataFrame(prog_rows)
    P.to_csv(IN / "fish_cv_program_means.csv", index=False)
    with pd.option_context("display.width", 320, "display.max_columns", 40, "display.max_colwidth", 40):
        print(W.round(3).to_string(index=False)); print(); print(P.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
