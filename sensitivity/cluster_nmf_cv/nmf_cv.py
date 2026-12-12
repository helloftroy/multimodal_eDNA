#!/usr/bin/env python3
"""Repeated grouped 5-fold CatBoost CV of NMF component scores (standalone: numpy, pandas, scikit-learn, catboost).

Inputs: inputs/{assay}_nmf_cv_inputs.npz from build_inputs.py. One task = (assay, k, scheme); list them with
--list-tasks. Same model and fold logic as sensitivity/nmf_feature_block_cv.py: CatBoost RMSE, 300 iterations,
lr 0.05, depth 6, early stopping 30 on a grouped inner validation split (15/85 of training groups),
3 repeats with fold seeds 7 / 107 / 207. Feature sets are built from the stored atoms (see SETS).

  python nmf_cv.py --list-tasks
  python nmf_cv.py --task-id 0 --threads 8 --out-dir outputs
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ASSAYS = ["16s", "18s"]
SCHEMES = {"event_date": "group_event_date", "cruise": "group_cruise", "block12.6km": "group_block12p6km"}
SETS = {"metadata": ["metadata"], "granite": ["granite"], "metadata_plus_granite": ["metadata", "granite"],
        "physchem_all": ["physchem_all"], "owt": ["owt"], "seascape": ["seascape"],
        "olci": ["olci"], "metadata_plus_olci": ["metadata", "olci"]}
DEFAULT_SETS = ["metadata", "granite", "metadata_plus_granite"]  # metadata = baseline for the Granite comparison
REPEATS = 3


def load(assay, input_dir):
    return np.load(input_dir / f"{assay}_nmf_cv_inputs.npz", allow_pickle=False)


def tasks(input_dir):
    out = []
    for assay in ASSAYS:
        f = input_dir / f"{assay}_nmf_cv_inputs.npz"
        if f.exists():
            for k in load(assay, input_dir)["ks"]:
                for s in SCHEMES:
                    out.append((assay, int(k), s))
    return out


def make_folds(groups, n_folds, seed):  # identical to spatial_block_sensitivity.make_folds
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    g_int = np.array([perm[g] for g in groups])
    fold = np.full(len(groups), -1)
    for k, (_, te) in enumerate(GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=g_int)):
        fold[te] = k
    return fold


def inner_val(train_idx, groups, frac, seed):  # identical to spatial_block_sensitivity.inner_val
    rng = np.random.default_rng(seed)
    g = groups[train_idx]
    uniq = np.unique(g)
    n_val = max(1, int(round(len(uniq) * frac)))
    val_g = set(rng.choice(uniq, n_val, replace=False))
    m = np.array([x in val_g for x in g])
    return train_idx[~m], train_idx[m]


def feature_frame(d, atoms):
    parts = []
    for a in atoms:
        if a == "granite":
            parts.append(pd.DataFrame(d["granite"], columns=[f"granite_{i:03d}" for i in range(d["granite"].shape[1])]))
            continue
        parts.append(pd.DataFrame(d[a], columns=[f"{a}:{n}" for n in d[f"{a}_names"]]))
        if f"{a}_cat" in d.files and d[f"{a}_cat"].shape[1]:
            parts.append(pd.DataFrame(d[f"{a}_cat"].astype(str), columns=[f"{a}:{n}" for n in d[f"{a}_cat_names"]]))
    X = pd.concat(parts, axis=1)
    cats = [c for c in X.columns if X[c].dtype == object]
    return X, cats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=HERE / "inputs")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--task-id", type=int)
    p.add_argument("--list-tasks", action="store_true")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--sets", nargs="+", default=DEFAULT_SETS,
                   help=f"feature sets to fit (default {DEFAULT_SETS}; any of {list(SETS)} whose atoms exist)")
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--max-targets", type=int, help="smoke tests only")
    a = p.parse_args()
    T = tasks(a.input_dir)
    if a.list_tasks:
        for i, t in enumerate(T):
            print(i, *t)
        print(f"{len(T)} tasks -> use #SBATCH --array=0-{len(T) - 1}")
        return
    assay, k, scheme = T[a.task_id]
    d = load(assay, a.input_dir)
    groups = d[SCHEMES[scheme]].astype(str)
    Y = d[f"Y_k{k}"].astype(float)
    sets = {s: at for s, at in SETS.items() if all(x in d.files for x in at) and s in a.sets}
    feats = {s: feature_frame(d, at) for s, at in sets.items()}
    targets = [f"NMF{i}" for i in range(1, k + 1)][: a.max_targets]
    print(f"task {a.task_id}: {assay} k={k} scheme={scheme} rows={len(Y)} groups={len(np.unique(groups))} "
          f"sets={list(sets)}", flush=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows, oofs, t0 = [], [], time.time()
    for rep in range(REPEATS):
        fold = make_folds(groups, 5, 100 * rep + 7)
        for j, t in enumerate(targets):
            y = Y[:, j]
            for s, (X, cats) in feats.items():
                oof = np.full(len(y), np.nan)
                for f in range(5):
                    te = np.where(fold == f)[0]
                    tr, va = inner_val(np.where(fold != f)[0], groups, 0.15 / 0.85, 100 * rep + f)
                    m = CatBoostRegressor(loss_function="RMSE", eval_metric="RMSE", iterations=a.iterations,
                                          learning_rate=0.05, depth=6, random_seed=7, od_type="Iter", od_wait=30,
                                          verbose=False, allow_writing_files=False, thread_count=a.threads)
                    m.fit(Pool(X.iloc[tr], y[tr], cat_features=cats), eval_set=Pool(X.iloc[va], y[va], cat_features=cats),
                          use_best_model=True)
                    oof[te] = m.predict(Pool(X.iloc[te], cat_features=cats))
                    rows.append(dict(assay=assay, k=k, scheme=scheme, repeat=rep, fold=f, target=t, feature_set=s,
                                     n_test=len(te), r2=float(r2_score(y[te], oof[te]))))
                oofs.append(pd.DataFrame(dict(assay=assay, k=k, scheme=scheme, repeat=rep, target=t, feature_set=s,
                                              group_id=d["group_id"], group=groups, fold=fold, observed=y, oof_pred=oof)))
            print(f"  rep{rep} {t} done ({time.time() - t0:.0f} s)", flush=True)
    stem = f"{assay}_k{k}_{scheme}"
    pd.DataFrame(rows).to_csv(a.out_dir / f"{stem}_fold_metrics.csv", index=False)
    oof = pd.concat(oofs)
    oof.to_csv(a.out_dir / f"{stem}_oof.csv.gz", index=False, float_format="%.6g")
    pooled = (oof.groupby(["target", "feature_set", "repeat"]).apply(lambda x: r2_score(x.observed, x.oof_pred))
              .rename("pooled_r2").reset_index())
    summ = pooled.groupby(["target", "feature_set"]).pooled_r2.agg(["mean", "std"]).reset_index()
    summ.insert(0, "scheme", scheme); summ.insert(0, "k", k); summ.insert(0, "assay", assay)
    summ.to_csv(a.out_dir / f"{stem}_summary.csv", index=False)
    print(summ.groupby("feature_set")["mean"].mean().round(3).to_string(), flush=True)
    print(f"wrote {stem}_* in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
