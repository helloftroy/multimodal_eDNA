#!/usr/bin/env python3
"""Summarize cluster NMF CV outputs: per (assay, k, scheme) mean pooled-OOF R² over components for metadata,
Granite, metadata+Granite, and paired cluster bootstraps (2,000 draws; resampling the scheme's own groups;
each draw averages R² over components and the 3 repeats) of metadata+Granite − metadata and Granite − metadata.
Also per-component metadata+Granite − metadata for every k. Writes outputs/summary_by_k.csv, outputs/components_by_k.csv."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

OUT = Path(__file__).parent / "outputs"
N_BOOT = 2000


def boot(o, a, b, n_boot=N_BOOT, seed=7):
    """o: OOF rows of one (assay,k,scheme). Returns point and CI of mean R²(a) − mean R²(b)."""
    piv = {}
    for fs in (a, b):
        s = o[o.feature_set == fs]
        piv[fs] = [(g.observed.values, g.oof_pred.values) for _, g in s.sort_values("group_id").groupby(["repeat", "target"])]
    groups = o[(o.feature_set == a)].sort_values("group_id").groupby(["repeat", "target"]).get_group(
        next(iter(o.groupby(["repeat", "target"]).groups))).group.astype(str).values
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stat = lambda idx: np.mean([r2_score(y[idx], p[idx]) for y, p in piv[a]]) - np.mean([r2_score(y[idx], p[idx]) for y, p in piv[b]])
    d0 = stat(np.arange(len(groups)))
    d = np.array([stat(np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])) for _ in range(n_boot)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d0, lo, hi, float(np.mean(d <= 0)), len(uniq)


def main():
    rows, comp = [], []
    for f in sorted(glob.glob(str(OUT / "*_oof.csv.gz"))):
        o = pd.read_csv(f)
        assay, k, scheme = o.assay.iloc[0], int(o.k.iloc[0]), o.scheme.iloc[0]
        r2 = o.groupby(["feature_set", "target", "repeat"]).apply(lambda x: r2_score(x.observed, x.oof_pred)).groupby(["feature_set", "target"]).mean()
        m = r2.groupby("feature_set").mean()
        rec = dict(assay=assay, k=k, scheme=scheme, metadata=m["metadata"], granite=m["granite"], metadata_plus_granite=m["metadata_plus_granite"])
        for a, name in [("metadata_plus_granite", "mdG_minus_md"), ("granite", "G_minus_md")]:
            d0, lo, hi, p, ng = boot(o, a, "metadata")
            rec.update({name: d0, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_p_le0": p})
        rec["n_groups"] = ng
        rows.append(rec)
        for t in sorted(o.target.unique(), key=lambda c: int(c[3:])):
            comp.append(dict(assay=assay, k=k, scheme=scheme, target=t, metadata=r2["metadata", t], granite=r2["granite", t],
                             metadata_plus_granite=r2["metadata_plus_granite", t],
                             mdG_minus_md=r2["metadata_plus_granite", t] - r2["metadata", t]))
        print(f"{assay} k{k} {scheme} done", flush=True)
    S = pd.DataFrame(rows).sort_values(["assay", "scheme", "k"])
    S.to_csv(OUT / "summary_by_k.csv", index=False)
    pd.DataFrame(comp).to_csv(OUT / "components_by_k.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
