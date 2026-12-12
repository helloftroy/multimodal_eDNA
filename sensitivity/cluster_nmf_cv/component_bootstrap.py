#!/usr/bin/env python3
"""Per-component paired cluster bootstraps for the cluster NMF CV (every assay × k × scheme × component).
For each component: pooled-OOF R² (mean of 3 repeats) for metadata, Granite, metadata+Granite, and 95% CIs
(2,000 draws, resampling the scheme's groups) for metadata+Granite − metadata and Granite − metadata.
Writes outputs/components_by_k_bootstrap.csv."""
from __future__ import annotations

import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import summarize_nmf_cv as sn

OUT = Path(__file__).parent / "outputs"


def one(f):
    o = pd.read_csv(f)
    rows = []
    for t, g in o.groupby("target"):
        r2 = g.groupby(["feature_set", "repeat"]).apply(lambda x: sn.r2_score(x.observed, x.oof_pred)).groupby("feature_set").mean()
        rec = dict(assay=g.assay.iloc[0], k=int(g.k.iloc[0]), scheme=g.scheme.iloc[0], target=t,
                   metadata=r2["metadata"], granite=r2["granite"], metadata_plus_granite=r2["metadata_plus_granite"])
        for a, name in [("metadata_plus_granite", "mdG_minus_md"), ("granite", "G_minus_md")]:
            d0, lo, hi, p, ng = sn.boot(g, a, "metadata")
            rec.update({name: d0, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_p_le0": p})
        rec["n_groups"] = ng
        rows.append(rec)
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(str(OUT / "*_oof.csv.gz")))
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(one, files) for r in rs]
    d = pd.DataFrame(rows)
    d["n"] = d.target.str[3:].astype(int)
    d = d.sort_values(["assay", "k", "n", "scheme"]).drop(columns="n")
    d.to_csv(OUT / "components_by_k_bootstrap.csv", index=False)
    print(f"wrote {len(d)} rows")
