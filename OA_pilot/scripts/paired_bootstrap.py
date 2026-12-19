"""Paired day-block bootstrap of the R^2 difference between two feature sets, from the out-of-fold
predictions of oa_predictability.py (no refitting). Days are resampled with replacement (2,000 draws);
both sets are scored on the same resampled samples.

  python OA_pilot/scripts/paired_bootstrap.py results/predictions_cv_oefm_common.csv oefm_j5 granite
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
path, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
p = pd.read_csv(HERE / path if not Path(path).is_absolute() else path)
oa = pd.read_csv(HERE / "data" / "oa_surface.csv", usecols=["oa_id", "time_utc"])
p = p.merge(oa, on="oa_id")
p["day"] = p["time_utc"].str[:10]
rng = np.random.default_rng(0)
rows = []
for (t, m), g in p.groupby(["target", "model"]):
    w = g.pivot_table(index=["oa_id", "day", "y"], columns="features", values="pred").reset_index()
    if a not in w or b not in w:
        continue
    days = w["day"].unique()
    idx = {d: np.flatnonzero(w["day"].values == d) for d in days}
    y, pa, pb = w["y"].values, w[a].values, w[b].values

    def r2(i, pr):
        return 1 - np.sum((y[i] - pr[i]) ** 2) / np.sum((y[i] - y[i].mean()) ** 2)

    allix = np.arange(len(y))
    diffs = []
    for _ in range(2000):
        i = np.concatenate([idx[d] for d in rng.choice(days, len(days))])
        diffs.append(r2(i, pa) - r2(i, pb))
    diffs = np.array(diffs)
    rows.append({"target": t, "model": m, f"r2_{a}": r2(allix, pa), f"r2_{b}": r2(allix, pb),
                 "diff": r2(allix, pa) - r2(allix, pb), "lo95": np.quantile(diffs, 0.025),
                 "hi95": np.quantile(diffs, 0.975), "share_a_better": (diffs > 0).mean()})
out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
out.to_csv(HERE / "results" / f"bootstrap_{a}_vs_{b}{Path(path).stem.replace('predictions_cv', '')}.csv", index=False, float_format="%.4f")
