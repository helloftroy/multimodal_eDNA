#!/usr/bin/env python3
"""Repeated 5-fold CV of the combined fish presence/hotspot models, every feature set on identical folds.

The fish analogue of nmf_feature_block_cv.py. Uses the exact feature matrices of the combined
three-program housekeeping runs (GF + CRCP + FWC-FIM, 29,162 events, 30 species targets):
  granite_only            run 01: 512-d pooled Granite embedding
  metadata_housekeeping   run 03: 'granite' metadata preset (tile lat/lon, match gap/distance, month cycle, ...)
  metadata                run 04: 'catboost' metadata preset (10 numeric + 27 one-hot = 37 features)
  metadata_plus_granite   run 05: 512 + 37
Model per species as in train_catboost_granite_bins.py: 3-bin CatBoost MultiClass (zero / present /
hotspot = count ≥ 75th pct of training positives), 500 iterations, lr 0.05, depth 6, early stopping 50
on an inner validation split. Each species is fitted on its own program's rows.

Schemes: "random" (rows, like the original 60/20/20 split), "year_month" (survey month held out as a
whole: temporal hold-out; GF dates are month-resolution) and "block12.6km" (spatial blocks).
One (scheme, repeat, program) per call so it can run as a SLURM array (3 × 3 × 3 = 27 tasks).

  prepare (Mac, once):  python fish_feature_set_cv.py --prepare
  run one task:         python fish_feature_set_cv.py --task-id 0 --threads 16
  list tasks:           python fish_feature_set_cv.py --list-tasks
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COMBINED = HERE.parent / "fish/model_runs/prediction_map_artifact_exports/combined_no_ecology_prediction_map_artifacts.zip"
INPUT_NPZ = HERE / "fish_combined_feature_sets.npz"
RUNS = {"granite_only": "01_satellite_only_no_ecology", "metadata_housekeeping": "03_metadata_only_granite_no_ecology",
        "metadata": "04_metadata_only_catboost_no_ecology"}
FEATURE_SETS = ["metadata", "metadata_housekeeping", "metadata_plus_granite", "granite_only"]
PROGRAMS = ["gf", "crcp", "fwc_fim"]
SCHEMES = ["random", "year_month", "block12.6km"]
REPEATS = 3


def tasks():
    return [(s, r, p) for s in SCHEMES for r in range(REPEATS) for p in PROGRAMS]


def block_ids(lat, lon, km):  # identical to spatial_block_sensitivity.block_ids
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    lat0 = np.deg2rad(np.nanmean(lat))
    y = lat * 110.574
    x = lon * 111.320 * np.cos(lat0)
    return np.array([f"{int(a)}_{int(b)}" for a, b in zip(np.floor(x / km), np.floor(y / km))])


def make_folds(groups, n_folds, seed):  # identical to spatial_block_sensitivity.make_folds
    from sklearn.model_selection import GroupKFold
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


def prepare():
    z = zipfile.ZipFile(COMBINED)
    mats = {k: np.load(io.BytesIO(z.read(f"runs/{r}/feature_matrix.npy"))).astype(np.float32) for k, r in RUNS.items()}
    full = np.load(io.BytesIO(z.read("runs/05_satellite_plus_catboost_metadata_no_ecology/feature_matrix.npy")))
    assert np.allclose(full, np.hstack([mats["granite_only"], mats["metadata"]])), "run 05 != [01 | 04]"
    man = pd.read_csv(z.open("inputs/combined_top10_granite_manifest.csv"), low_memory=False)
    targets = [l.strip() for l in z.read("inputs/combined_top10_granite_targets.txt").decode().splitlines() if l.strip()]
    assert len(man) == len(full) == 29162 and len(targets) == 30
    Y = np.column_stack([pd.to_numeric(man[t], errors="coerce").to_numpy(float) for t in targets])
    np.savez_compressed(INPUT_NPZ, granite=mats["granite_only"], metadata=mats["metadata"],
                        metadata_housekeeping=mats["metadata_housekeeping"], Y=Y, targets=np.array(targets, dtype="U"),
                        lat=man.fish_lat.to_numpy(float), lon=man.fish_lon.to_numpy(float),
                        year_month=pd.to_datetime(man.fish_time, utc=True).dt.strftime("%Y-%m").to_numpy().astype("U"),
                        tile=man.tile_path.astype(str).to_numpy().astype("U"), program=man.source_dataset.astype(str).to_numpy().astype("U"))
    print(f"wrote {INPUT_NPZ} ({INPUT_NPZ.stat().st_size / 1e6:.1f} MB); rows={len(man)} targets={len(targets)}")
    print("available rows per program:", man.source_dataset.value_counts().to_dict())


def run_task(args):
    from catboost import CatBoostClassifier
    scheme, rep, program = tasks()[args.task_id]
    d = np.load(args.input, allow_pickle=False)
    X = {"metadata": d["metadata"], "metadata_housekeeping": d["metadata_housekeeping"], "granite_only": d["granite"]}
    X["metadata_plus_granite"] = np.hstack([d["granite"], d["metadata"]])
    sets = [s for s in FEATURE_SETS if not args.sets or s in args.sets]
    Y, targets = d["Y"], [str(t) for t in d["targets"]]
    n = len(Y)
    if scheme == "random":
        groups = np.arange(n).astype(str)
    elif scheme == "year_month":
        groups = d["year_month"].astype(str)
    else:
        groups = block_ids(d["lat"], d["lon"], 12.6)
    seed = 7 + rep
    fold = make_folds(groups, 5, seed)  # one assignment over all rows, shared by programs and feature sets
    ts = [t for t in targets if t.startswith(program + "__")][: args.max_targets]
    print(f"task {args.task_id}: scheme={scheme} repeat={rep} (fold seed {seed}) program={program} "
          f"groups={len(np.unique(groups))} targets={len(ts)} sets={sets}", flush=True)
    out = []
    t0 = time.time()
    for t in ts:
        counts = Y[:, targets.index(t)]
        avail = np.isfinite(counts)
        for k in range(5):
            te = np.where((fold == k) & avail)[0]
            tr_all = np.where((fold != k) & avail)[0]
            tr, va = inner_val(tr_all, groups, 0.25, seed + k)  # 0.2 / 0.8 → original 60/20/20
            pos = counts[tr][counts[tr] > 0]
            thr = float(np.quantile(pos, 0.75)) if len(pos) else 1.0
            bins = np.where(counts <= 0, 0, np.where(counts >= thr, 2, 1))
            for s in sets:
                m = CatBoostClassifier(iterations=args.iterations, learning_rate=0.05, depth=6, loss_function="MultiClass",
                                       eval_metric="MultiClass", random_seed=7, od_type="Iter", od_wait=50,
                                       verbose=False, allow_writing_files=False, thread_count=args.threads)
                m.fit(X[s][tr], bins[tr], eval_set=(X[s][va], bins[va]), use_best_model=True)
                pr = m.predict_proba(X[s][te])
                P = np.zeros((len(te), 3))
                for j, c in enumerate(m.classes_):
                    P[:, int(c)] = pr[:, j]
                out.append(pd.DataFrame(dict(scheme=scheme, repeat=rep, program=program, target=t, feature_set=s,
                                             row=te, fold=k, group=groups[te], count=counts[te], obs_bin=bins[te],
                                             p_zero=P[:, 0], p_present=P[:, 1], p_hotspot=P[:, 2],
                                             best_iter=m.get_best_iteration())))
        print(f"  {t} done ({time.time() - t0:.0f} s)", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    f = args.out_dir / f"fish_cv_{scheme}_r{rep}_{program}.csv.gz"
    pd.concat(out).to_csv(f, index=False, float_format="%.6g")
    print(f"wrote {f} in {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--list-tasks", action="store_true")
    p.add_argument("--task-id", type=int)
    p.add_argument("--input", type=Path, default=INPUT_NPZ)
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs" / "fish_feature_set_cv")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--max-targets", type=int, default=None, help="smoke tests only")
    p.add_argument("--sets", nargs="+", help="subset of feature sets (smoke tests only)")
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.list_tasks:
        for i, t in enumerate(tasks()):
            print(i, *t)
    elif args.task_id is not None:
        run_task(args)
    else:
        p.error("give --prepare, --list-tasks or --task-id")


if __name__ == "__main__":
    main()
