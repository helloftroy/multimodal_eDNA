#!/usr/bin/env python3
"""Summarize the repeated grouped 5-fold CV of all NMF feature blocks (nmf_feature_block_cv.py).

Per component and scheme: CV winner (pooled OOF R², mean of 3 repeats), the best Granite-containing
set and its rank, the original single-split winner, and a paired cluster bootstrap of
(winner − best Granite set) resampling the CV's own groups (event dates or 12.6 km blocks);
each draw averages R² over the 3 repeats. Also the per-feature-set mean R² over components.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

HERE = Path(__file__).parent
CV = HERE / "outputs" / "nmf_feature_block_cv"
ORIG = Path("/Users/hellpark/multimodal_seusmbol/eDNA_data_sources/processed/catboost_nmf_feature_block_runs/best_model_per_nmf")
FILES = {"16s": "16s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7", "18s": "18s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7_NMF8"}
N_BOOT = 2000


def paired_boot(oof, a, b, n_boot=N_BOOT, seed=7):
    """R²(a) − R²(b) on shared rows, resampling whole CV groups; R² averaged over repeats per draw."""
    reps = sorted(oof["repeat"].unique())
    piv = {}
    for blk in (a, b):
        s = oof[oof.block == blk]
        piv[blk] = [s[s["repeat"] == r].sort_values("group_id") for r in reps]
    groups = piv[a][0].group.astype(str).values
    for blk in (a, b):
        for t in piv[blk]:
            assert (t.group_id.values == piv[a][0].group_id.values).all()
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)

    def stat(idx):
        ra = np.mean([r2_score(t.observed.values[idx], t.oof_pred.values[idx]) for t in piv[a]])
        rb = np.mean([r2_score(t.observed.values[idx], t.oof_pred.values[idx]) for t in piv[b]])
        return ra - rb

    d0 = stat(np.arange(len(groups)))
    d = np.array([stat(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])) for _ in range(n_boot)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d0, lo, hi, float(np.mean(d <= 0)), len(uniq)


def main():
    orig_best = pd.read_csv(ORIG / "catboost_nmf_best_model_per_component.csv")
    orig_all = pd.read_csv(ORIG / "catboost_nmf_all_model_best_by_feature.csv")
    win_rows, mean_rows = [], []
    for assay, stem in FILES.items():
        s = pd.read_csv(CV / f"{stem}_summary.csv")
        oof = pd.read_csv(CV / f"{stem}_oof.csv.gz")
        ob = orig_best[orig_best.assay == assay].set_index("target")
        oa = orig_all[orig_all.assay == assay]
        for (t, scheme), g in s.groupby(["target", "scheme"]):
            g = g.sort_values("pooled_r2", ascending=False).reset_index(drop=True)
            g["rank"] = np.arange(1, len(g) + 1)
            w = g.iloc[0]
            gr = g[g.block.str.contains("granite")].iloc[0]
            go = g[g.block == "granite"].iloc[0]
            ob_blk = ob.loc[t, "feature_block"]
            ob_cv = g[g.block == ob_blk]
            sub = oof[(oof.target == t) & (oof.scheme == scheme)]
            if w.block != gr.block:
                d0, lo, hi, p, ng = paired_boot(sub, w.block, gr.block)
            else:
                d0 = lo = hi = p = np.nan; ng = sub.group.nunique()
            win_rows.append(dict(
                assay=assay, target=t, scheme=scheme, n_groups=ng,
                cv_winner=w.block, cv_winner_r2=w.pooled_r2, cv_winner_repeats_won=w.n_repeats_best,
                runner_up=g.iloc[1].block, runner_up_r2=g.iloc[1].pooled_r2,
                best_granite=gr.block, best_granite_r2=gr.pooled_r2, best_granite_rank=int(gr["rank"]),
                winner_minus_granite=d0, diff_ci_lo=lo, diff_ci_hi=hi, p_boot_le0=p,
                granite_only_cv_r2=go.pooled_r2, granite_only_rank=int(go["rank"]),
                orig_winner=ob_blk, orig_winner_test_r2=ob.loc[t, "test_r2"],
                orig_winner_cv_r2=ob_cv.pooled_r2.iloc[0] if len(ob_cv) else np.nan,
                orig_winner_cv_rank=int(ob_cv["rank"].iloc[0]) if len(ob_cv) else np.nan,
                orig_granite_only_test_r2=oa[(oa.target == t) & (oa.feature_block == "granite")].test_r2.iloc[0],
                winner_changed=w.block != ob_blk))
        # per-feature-set mean over components (Fig 7c analogue), alongside original single-split mean
        m = s.groupby(["scheme", "block"]).pooled_r2.mean().unstack(0)
        o = oa.groupby("feature_block").test_r2.mean()
        m["orig_single_split_mean"] = o.reindex(m.index)
        m["assay"] = assay
        mean_rows.append(m.reset_index())
    W = pd.DataFrame(win_rows)
    M = pd.concat(mean_rows)
    W.to_csv(CV / "cv_winners_vs_original.csv", index=False)
    M.to_csv(CV / "cv_feature_set_means.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 60):
        cols = ["assay", "target", "scheme", "cv_winner", "cv_winner_r2", "cv_winner_repeats_won", "runner_up_r2",
                "best_granite", "best_granite_r2", "best_granite_rank", "winner_minus_granite", "diff_ci_lo", "diff_ci_hi",
                "orig_winner", "orig_winner_test_r2", "orig_winner_cv_rank", "granite_only_cv_r2", "orig_granite_only_test_r2"]
        print(W[cols].round(3).to_string(index=False))
        print()
        print(M.sort_values(["assay", "event_date"], ascending=[True, False]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
