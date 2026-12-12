#!/usr/bin/env python3
"""Repeated grouped 5-fold CV of the eDNA NMF feature-block comparison ("best model per component").

Rebuilds the same rows/features as eDNA_processing/run_selected_nmf_catboost_blocks.py (same CatBoost
settings), but evaluates every feature set on identical folds, repeated with several fold seeds:
  scheme "event_date": grouped by sampling date (the original split unit)
  scheme "block12.6km": 12.6 km spatial blocks
  scheme "cruise": grouped by cruise_id (30 non-overlapping 2–7-day cruises; a true temporal hold-out)
OWT / seascape features come from the cached per-row CSVs of the original runs (row order verified
by reproducing the original split). Granite embeddings come from the eDNA embedding bundle (aligned by
group_id). olci_raw_pooled is skipped (needs the raw tiles).

    python nmf_feature_block_cv.py --assay 18s --targets NMF5
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROJECT = REPO.parent
sys.path.insert(0, str(REPO / "eDNA_processing"))
sys.path.insert(0, str(HERE))
import run_selected_nmf_catboost_blocks as rb  # noqa: E402
import spatial_block_sensitivity as sbs  # noqa: E402

FB = PROJECT / "eDNA_data_sources/processed/catboost_nmf_feature_block_runs"
BUNDLE = REPO / "eDNA_processing/edna_physchem_granite_embeddings_bundle.zip"
ASSAYS = {
    "18s": dict(k=8, manifest=REPO / "eDNA_processing/edna_granite_physchem_manifest_18s_seed23_k8.csv",
                scores=PROJECT / "eDNA_data_sources/processed/hellinger_nmf_seed_sensitivity/seed_23/18s_hellinger_nmf_k8_scores.csv",
                raw_meta=PROJECT / "eDNA_data_sources/seusmbon_18S_metadata.tsv",
                cache_run="18s_hellinger_nmf_k8_owt_plus_seascape_20260713_120230",
                check_run="18s_hellinger_nmf_k8_metadata_no_gear_plus_granite_20260708_164005"),
    "16s": dict(k=7, manifest=REPO / "eDNA_processing/edna_granite_physchem_manifest.csv",
                scores=PROJECT / "eDNA_data_sources/processed/hellinger_nmf_exports/16s_hellinger_nmf_k7_scores.csv",
                raw_meta=PROJECT / "eDNA_data_sources/seusmbon_16S_metadata.tsv",
                cache_run="16s_hellinger_nmf_k7_owt_plus_seascape_20260713_120214",
                check_run="16s_hellinger_nmf_k7_metadata_no_gear_plus_granite_20260708_163901"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assay", choices=list(ASSAYS), required=True)
    p.add_argument("--targets", nargs="+")
    p.add_argument("--blocks", nargs="+", help="Default: every block that was run originally for this assay (minus olci_raw_pooled).")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--schemes", nargs="+", default=["event_date", "block12.6km"], choices=["event_date", "block12.6km", "cruise"])
    p.add_argument("--tag", default="", help="suffix for output file names (keeps earlier outputs)")
    p.add_argument("--olci-csv", type=Path, default=HERE / "olci_raw_pooled_features.csv",
                   help="export_olci_raw_pooled.py output; needed only for the olci_raw_pooled block")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs" / "nmf_feature_block_cv")
    p.add_argument("--check-original-split", action="store_true",
                   help="Also refit the original single split for the check run's block (calibration).")
    return p.parse_args()


def load_rows(cfg, assay):
    rows = [dict(r) for r in rb.read_csv(cfg["manifest"])]
    rows = [r for r in rows if r.get("assay", assay) == assay and r.get("transform", "hellinger") == "hellinger"]
    rows = rb.merge_scores(rows, rb.read_csv(cfg["scores"]))
    rb.add_legacy_feature_aliases(rows)
    rb.add_gear(rows, cfg["raw_meta"])
    rows = [r for r in rows if any(r.get(f"NMF{i}", "").strip() for i in range(1, cfg["k"] + 1))]
    rows = rb.filter_rows_to_embedding_bundle(rows, BUNDLE)
    return rows


def verify_row_order(rows, cfg, target):
    """Reproduce the original grouped split and compare its test group_ids with the saved predictions."""
    _, _, test_rows, _ = rb.split_grouped_random(rows, "event_date", 0.15, 0.15, 7)
    mine = {r["group_id"] for r in rb.rows_with_target(test_rows, target)}
    saved = pd.read_csv(FB / cfg["check_run"] / f"{target}_predictions.csv")
    theirs = set(saved[saved.split == "test"].group_id)
    return mine == theirs, len(mine), len(theirs)


def cached_block(cfg, rows, kind):
    if cfg["cache_run"] is None:
        raise SystemExit("No OWT/seascape cache configured for this assay.")
    path = FB / cfg["cache_run"] / f"{kind}_tile_features.csv"
    cache = rb.read_csv(path)
    assert len(cache) == len(rows), f"{kind} cache rows {len(cache)} != rows {len(rows)}"
    cat_col = "owt_class" if kind == "owt" else "seascape_class"
    names = list(cache[0].keys())
    mat = []
    for c in cache:
        vals = []
        for n in names:
            if n == cat_col:
                v = c.get(n, "")
                ok = v not in ("", "nan", "NaN") and np.isfinite(rb.parse_float(v))
                vals.append(str(int(float(v))) if ok else "missing")
            else:
                vals.append(rb.parse_float(c.get(n, "")))
        mat.append(vals)
    return np.asarray(mat, dtype=object), names, [cat_col]


def atom(cfg, rows, name, emb):
    if name == "metadata_no_gear":
        return rb.rows_to_matrix(rows, rb.METADATA_FEATURES), list(rb.METADATA_FEATURES), []
    if name == "metadata_with_gear":
        f = [*rb.METADATA_FEATURES, "gear"]
        return rb.rows_to_matrix(rows, f), f, ["gear"]
    if name == "physchem_all":
        return rb.rows_to_matrix(rows, rb.PHYS_ALL), list(rb.PHYS_ALL), []
    if name == "physchem_reduced":
        return rb.rows_to_matrix(rows, rb.PHYS_REDUCED), list(rb.PHYS_REDUCED), []
    if name == "granite":
        return emb.astype(object), [f"granite_{i:03d}" for i in range(emb.shape[1])], []
    if name in ("owt", "seascape"):
        return cached_block(cfg, rows, name)
    if name == "olci_raw_pooled":
        o = pd.read_csv(OLCI_CSV)
        o = o[o.assay == cfg["assay"]].drop_duplicates("group_id").set_index("group_id")
        cols = [c for c in o.columns if c.startswith("olci_ch")]
        return o.loc[[r["group_id"] for r in rows], cols].to_numpy(np.float32).astype(object), cols, []
    raise ValueError(name)


def build_block(cfg, rows, block, emb):
    parts = ["metadata_with_gear"] if block == "metadata_with_gear" else block.split("_plus_")
    mats, names, cats = [], [], []
    for p in parts:
        m, n, c = atom(cfg, rows, p, emb)
        mats.append(m); names.extend(n); cats.extend(c)
    X = np.hstack(mats)
    cat_idx = [names.index(c) for c in cats]
    if not cat_idx:
        X = X.astype(np.float32)
    return X, names, cat_idx


def fit_predict(X, y, cat_idx, tr, va, te, threads):
    m = CatBoostRegressor(loss_function="RMSE", eval_metric="RMSE", iterations=300, learning_rate=0.05, depth=6,
                          random_seed=7, od_type="Iter", od_wait=30, verbose=False, allow_writing_files=False,
                          thread_count=threads)
    m.fit(Pool(X[tr], y[tr], cat_features=cat_idx), eval_set=Pool(X[va], y[va], cat_features=cat_idx), use_best_model=True)
    return m.predict(Pool(X[te], cat_features=cat_idx))


def main():
    global OLCI_CSV
    args = parse_args()
    OLCI_CSV = args.olci_csv
    cfg = dict(ASSAYS[args.assay], assay=args.assay)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(cfg, args.assay)
    targets = args.targets or [f"NMF{i}" for i in range(1, cfg["k"] + 1)]
    ok, n1, n2 = verify_row_order(rows, cfg, targets[0])
    print(f"rows={len(rows)}; original split reproduced: {ok} (test {n1} vs saved {n2})", flush=True)
    if not ok:
        raise SystemExit("Row order / split does not reproduce the original run; cached OWT/seascape alignment unsafe.")

    with zipfile.ZipFile(BUNDLE) as z:
        bmeta = pd.read_csv(z.open("metadata.csv")); bemb = np.load(z.open("embeddings.npy")).astype(np.float32)
    pos = dict(zip(bmeta.group_id.astype(str), range(len(bmeta))))
    emb = bemb[[pos[r["group_id"]] for r in rows]]

    blocks = args.blocks or sorted({
        p.name.split(f"_nmf_k{cfg['k']}_", 1)[1].rsplit("_2026", 1)[0]
        for p in FB.glob(f"{args.assay}_hellinger_nmf_k{cfg['k']}_*") if p.is_dir()
    } - {"olci_raw_pooled"} | {"metadata_no_gear_plus_granite_plus_physchem_reduced"})
    if cfg["cache_run"] is None:
        blocks = [b for b in blocks if "owt" not in b and "seascape" not in b]
    print("blocks:", blocks, flush=True)

    lat = np.array([rb.parse_float(r.get("lat", "")) for r in rows])
    lon = np.array([rb.parse_float(r.get("lon", "")) for r in rows])
    groups_by_scheme = {"event_date": np.array([rb.split_group_key(r, "event_date") for r in rows])}
    groups_by_scheme["block12.6km"] = sbs.block_ids(lat, lon, 12.6)
    groups_by_scheme["cruise"] = np.array([r.get("cruise_id", "") for r in rows])
    assert (groups_by_scheme["cruise"] != "").all(), "rows without cruise_id"

    if args.check_original_split:
        train_rows, val_rows, test_rows, _ = rb.split_grouped_random(rows, "event_date", 0.15, 0.15, 7)
        idx = {id(r): i for i, r in enumerate(rows)}
        blk = "metadata_no_gear_plus_granite"
        X, names, cat_idx = build_block(cfg, rows, blk, emb)
        for t in targets:
            y = np.array([rb.parse_float(r.get(t, "")) for r in rows])
            tr = [idx[id(r)] for r in rb.rows_with_target(train_rows, t)]
            va = [idx[id(r)] for r in rb.rows_with_target(val_rows, t)]
            te = [idx[id(r)] for r in rb.rows_with_target(test_rows, t)]
            pred = fit_predict(X, y, cat_idx, tr, va, te, args.threads)
            orig = pd.read_csv(FB / cfg["check_run"] / "summary.csv").set_index("target").test_r2.get(t)
            print(f"[calibration] original split {blk} {t}: refit R²={r2_score(y[te], pred):.3f} vs original {orig:.3f}", flush=True)

    feats = {b: build_block(cfg, rows, b, emb) for b in blocks}
    records, oof_records = [], []
    t0 = time.time()
    for scheme in args.schemes:
        groups = groups_by_scheme[scheme]
        for rep in range(args.repeats):
            fold = sbs.make_folds(groups, args.n_folds, 100 * rep + 7)
            for t in targets:
                y = np.array([rb.parse_float(r.get(t, "")) for r in rows])
                fin = np.isfinite(y)
                for b in blocks:
                    X, names, cat_idx = feats[b]
                    oof = np.full(len(rows), np.nan)
                    for k in range(args.n_folds):
                        te = np.where((fold == k) & fin)[0]
                        tr_all = np.where((fold != k) & fin)[0]
                        tr, va = sbs.inner_val(tr_all, groups, 0.15 / 0.85, 100 * rep + k)
                        oof[te] = fit_predict(X, y, cat_idx, tr, va, te, args.threads)
                        records.append(dict(assay=args.assay, target=t, scheme=scheme, repeat=rep, fold=k, block=b,
                                            n_test=len(te), r2=float(r2_score(y[te], oof[te]))))
                    oof_records.append(pd.DataFrame(dict(assay=args.assay, target=t, scheme=scheme, repeat=rep, block=b,
                                                         group_id=[r["group_id"] for r in rows], observed=y, oof_pred=oof,
                                                         fold=fold, group=groups)))
                print(f"  {scheme} rep{rep} {t} done ({time.time() - t0:.0f}s)", flush=True)
    tag = f"{args.assay}_{'_'.join(targets)}{args.tag}"
    fm = pd.DataFrame(records)
    fm.to_csv(args.out_dir / f"{tag}_fold_metrics.csv", index=False)
    oof = pd.concat(oof_records)
    oof.to_csv(args.out_dir / f"{tag}_oof.csv.gz", index=False)

    # summary: mean-of-folds and pooled-OOF R² per repeat, then averaged over repeats
    pooled = (oof.dropna(subset=["oof_pred"]).groupby(["target", "scheme", "repeat", "block"])
              .apply(lambda d: r2_score(d.observed, d.oof_pred)).rename("pooled_r2").reset_index())
    fold_mean = fm.groupby(["target", "scheme", "repeat", "block"]).r2.mean().rename("fold_mean_r2").reset_index()
    s = fold_mean.merge(pooled)
    summ = s.groupby(["target", "scheme", "block"]).agg(fold_mean_r2=("fold_mean_r2", "mean"), pooled_r2=("pooled_r2", "mean"),
                                                         pooled_r2_sd_over_repeats=("pooled_r2", "std")).reset_index()
    wins = s.loc[s.groupby(["target", "scheme", "repeat"]).pooled_r2.idxmax()].groupby(["target", "scheme", "block"]).size()
    summ["n_repeats_best"] = summ.set_index(["target", "scheme", "block"]).index.map(wins).fillna(0).astype(int)
    summ = summ.sort_values(["target", "scheme", "pooled_r2"], ascending=[True, True, False])
    summ.to_csv(args.out_dir / f"{tag}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for (t, sc), d in summ.groupby(["target", "scheme"], sort=False):
            print(f"\n== {args.assay} {t} | {sc} (top 8 by pooled OOF R², mean of {args.repeats} repeats) ==")
            print(d.head(8).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
