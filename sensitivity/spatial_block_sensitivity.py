#!/usr/bin/env python3
"""Spatial-block sensitivity + cross-fitted residual heads (fish + eDNA NMF).

Stage 1: K-fold CV of the original CatBoost setups under two fold schemes
  - "random"  : original-style (fish = random rows; eDNA = grouped by event date)
  - "block<B>": spatial blocks of B km (equal-area-ish lat/lon grid), grouped K-fold
Inside each training fold a grouped validation subset is held out for early stopping,
mirroring the original train/val/test protocol.

Stage 2: residual heads trained on cross-fitted out-of-fold (OOF) residuals with the
same fold assignment. Feature sets: granite, metadata (control), granite+metadata.

Outputs summary CSVs only (no figures).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parent
sys.path.insert(0, str(REPO / "eDNA_processing"))

FISH_MANIFEST = REPO / "fish" / "gf_maxn_top10_granite_manifest.csv"
FISH_BUNDLE = PROJECT / "gf_granite_fish_embeddings_bundle.zip"
FISH_META = ["fish_year", "fish_month", "fish_dayofyear_sin", "fish_dayofyear_cos", "fish_lat", "fish_lon",
             "distance_to_shore_km", "log10_distance_to_shore_km", "ocean_depth_m", "log10_ocean_depth_m"]
FISH_TARGETS = ["Calamus_sp", "Epinephelus_morio", "Lutjanus_synagris", "Halichoeres_sp", "Lutjanus_griseus",
                "Rhomboplites_aurorubens", "Diplectrum_sp", "Haemulon_plumierii", "Balistes_capriscus",
                "Ocyurus_chrysurus"]
EDNA_BUNDLE = REPO / "eDNA_processing" / "edna_physchem_granite_embeddings_bundle.zip"
EDNA_RUNS = {
    "16s_k7": PROJECT / "eDNA_data_sources/processed/catboost_nmf_runs_no_sample_depth/16s_hellinger_nmf_k7_metadata_20260708_195554",
    "18s_k8_seed23": PROJECT / "eDNA_data_sources/processed/catboost_nmf_runs_no_sample_depth/seed_23/18s_hellinger_nmf_k8_metadata_20260708_195612",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--part", choices=["fish", "edna", "all"], default="all")
    p.add_argument("--block-km", type=float, nargs="+", default=[12.6])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fish-targets", nargs="+", default=FISH_TARGETS)
    p.add_argument("--skip-heads", action="store_true")
    p.add_argument("--variants", nargs="+", help="Only run these model variants (e.g. granite_only granite_only_graniterows).")
    p.add_argument("--tag", default="", help="Suffix for output file names.")
    p.add_argument("--fish-manifest", type=Path, default=FISH_MANIFEST)
    p.add_argument("--fish-bundle", type=Path, default=FISH_BUNDLE)
    return p.parse_args()


# ---------------------------------------------------------------- folds
def block_ids(lat, lon, km):
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    lat0 = np.deg2rad(np.nanmean(lat))
    y = lat * 110.574
    x = lon * 111.320 * np.cos(lat0)
    return np.array([f"{int(a)}_{int(b)}" for a, b in zip(np.floor(x / km), np.floor(y / km))])


def make_folds(groups, n_folds, seed):
    """Grouped K-fold with groups shuffled (GroupKFold balances sizes)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    g_int = np.array([perm[g] for g in groups])
    fold = np.full(len(groups), -1)
    for k, (_, te) in enumerate(GroupKFold(n_splits=n_folds).split(np.zeros(len(groups)), groups=g_int)):
        fold[te] = k
    return fold


def inner_val(train_idx, groups, frac, seed):
    rng = np.random.default_rng(seed)
    g = groups[train_idx]
    uniq = np.unique(g)
    n_val = max(1, int(round(len(uniq) * frac)))
    val_g = set(rng.choice(uniq, n_val, replace=False))
    m = np.array([x in val_g for x in g])
    return train_idx[~m], train_idx[m]


def tile_overlap(fold, tiles):
    hits = 0
    for k in np.unique(fold):
        tr = set(tiles[fold != k]); te = tiles[fold == k]
        hits += sum(t in tr for t in te)
    return hits / len(tiles)


# ---------------------------------------------------------------- metrics
def safe(fn, y, p):
    y = np.asarray(y)
    return float(fn(y, p)) if len(np.unique(y)) > 1 else np.nan


# ---------------------------------------------------------------- residual heads
def residual_heads(tag, target, X_sets, resid, fold, threads, seed):
    """Sign classifier + abs-residual regressor with CV on given folds (OOF pooled metrics)."""
    rows = []
    sign = (resid > 0).astype(int)
    absr = np.abs(resid)
    for fs, X in X_sets.items():
        p_sign = np.full(len(resid), np.nan); p_abs = np.full(len(resid), np.nan); p_val = np.full(len(resid), np.nan)
        for k in np.unique(fold):
            tr = np.where(fold != k)[0]; te = np.where(fold == k)[0]
            kw = dict(iterations=250, depth=4, learning_rate=0.04, random_seed=seed, verbose=False,
                      allow_writing_files=False, thread_count=threads)
            if len(np.unique(sign[tr])) == 2:
                c = CatBoostClassifier(loss_function="Logloss", **kw).fit(X[tr], sign[tr])
                p_sign[te] = c.predict_proba(X[te])[:, 1]
            p_abs[te] = CatBoostRegressor(loss_function="RMSE", **kw).fit(X[tr], absr[tr]).predict(X[te])
            p_val[te] = CatBoostRegressor(loss_function="RMSE", **kw).fit(X[tr], resid[tr]).predict(X[te])
        ok = ~np.isnan(p_sign)
        rows.append(dict(tag, target=target, feature_set=fs, n=len(resid),
                         sign_pos_rate=float(sign.mean()),
                         sign_auroc=safe(roc_auc_score, sign[ok], p_sign[ok]),
                         sign_auprc=safe(average_precision_score, sign[ok], p_sign[ok]),
                         abs_residual_r2=float(r2_score(absr, p_abs)),
                         residual_value_r2=float(r2_score(resid, p_val))))
    return rows


# ---------------------------------------------------------------- fish
def run_fish(args, schemes_out, head_out, oof_out):
    man = pd.read_csv(args.fish_manifest)
    with zipfile.ZipFile(args.fish_bundle) as z:
        meta = pd.read_csv(z.open("metadata.csv")); emb = np.load(z.open("embeddings.npy")).astype(np.float32)
    assert len(meta) == len(man) and (meta.row_index.values == np.arange(len(man))).all()
    assert np.allclose(meta.fish_lat.values, man.fish_lat.values)
    t = pd.to_datetime(man.fish_time, utc=True)
    doy = t.dt.dayofyear.values
    man["fish_year"] = t.dt.year; man["fish_month"] = t.dt.month
    man["fish_dayofyear_sin"] = np.sin(2 * np.pi * doy / 365.25); man["fish_dayofyear_cos"] = np.cos(2 * np.pi * doy / 365.25)
    Xm = man[FISH_META].to_numpy(np.float32)
    feats = {"metadata_only": Xm, "metadata_plus_granite": np.hstack([emb, Xm]), "granite_only": emb}
    if args.variants:
        feats = {k: v for k, v in feats.items() if k in args.variants}
    else:
        feats.pop("granite_only")
    tiles = man.tile_path.astype(str).values
    n = len(man)

    schemes = {"random": (np.arange(n).astype(str))}
    for km in args.block_km:
        schemes[f"block{km:g}km"] = block_ids(man.fish_lat, man.fish_lon, km)

    for sname, groups in schemes.items():
        fold = make_folds(groups, args.n_folds, args.seed)
        print(f"[fish] {sname}: groups={len(np.unique(groups))} test-rows-with-tile-in-train={tile_overlap(fold, tiles):.3f}", flush=True)
        for target in args.fish_targets:
            counts = pd.to_numeric(man[target], errors="coerce").values
            avail = np.isfinite(counts)
            oof = {fs: np.full(n, np.nan) for fs in feats}
            for k in range(args.n_folds):
                te = np.where((fold == k) & avail)[0]
                tr_all = np.where((fold != k) & avail)[0]
                tr, va = inner_val(tr_all, groups, 0.25, args.seed + k)  # 0.2/(0.8) -> original 60/20/20
                pos = counts[tr][counts[tr] > 0]
                thr = np.quantile(pos, 0.75) if len(pos) else np.inf
                bins = np.where(counts <= 0, 0, np.where(counts >= thr, 2, 1))
                for fs, X in feats.items():
                    m = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, loss_function="MultiClass",
                                           random_seed=args.seed, od_type="Iter", od_wait=30, verbose=False,
                                           allow_writing_files=False, thread_count=args.threads)
                    m.fit(X[tr], bins[tr], eval_set=(X[va], bins[va]), use_best_model=True)
                    pr = m.predict_proba(X[te]); cls = list(m.classes_)
                    p0 = pr[:, cls.index(0)] if 0 in cls else np.zeros(len(te))
                    oof[fs][te] = 1 - p0
                    y = (counts[te] > 0).astype(int)
                    schemes_out.append(dict(part="fish", scheme=sname, model=fs, target=target, fold=k,
                                            n_test=len(te), prevalence=float(y.mean()),
                                            auprc=safe(average_precision_score, y, oof[fs][te]),
                                            auroc=safe(roc_auc_score, y, oof[fs][te])))
            y_all = (counts > 0).astype(float)
            for fs in feats:
                oof_out.append(pd.DataFrame(dict(part="fish", scheme=sname, model=fs, target=target,
                                                 row=np.arange(n), observed=y_all, oof_pred=oof[fs], fold=fold)))
            print(f"  [fish] {sname} {target} done", flush=True)
            if not args.skip_heads:
                ok = avail & ~np.isnan(oof["metadata_only"])
                resid = (y_all - oof["metadata_only"])[ok]  # same convention as fish/train_granite_residual_heads.py
                Xs = {"granite": emb[ok], "metadata": Xm[ok], "granite_plus_metadata": np.hstack([emb[ok], Xm[ok]])}
                head_out.extend(residual_heads(dict(part="fish", scheme=sname), target, Xs, resid, fold[ok],
                                               args.threads, args.seed))


# ---------------------------------------------------------------- eDNA
def load_edna_rows(run_dir):
    import train_catboost_edna_nmf as nmf_models
    cfg = json.loads((run_dir / "config.json").read_text())
    a = argparse.Namespace(**cfg)
    for key in ["nmf_dir", "nmf_scores", "metadata_csv", "satellite_csv"]:
        v = getattr(a, key)
        v = Path(v) if v else None
        if v is not None and not v.is_absolute():  # configs saved with cwd = multimodal_granite/
            v = (REPO / v).resolve()
        setattr(a, key, v)
    rows = nmf_models.pc_models.filter_rows(nmf_models.build_training_rows(a), a)
    feat_cols = [l.strip() for l in (run_dir / "feature_columns.txt").read_text().splitlines()[1:] if l.strip()]
    assert not any(c.endswith(" categorical") for c in feat_cols)
    pf = nmf_models.pc_models.parse_float
    df = pd.DataFrame({"group_id": [r.get("group_id", "") for r in rows],
                       "event_date": [r.get("eventDateZulu", "")[:10] for r in rows],
                       "lat": [pf(r.get("lat", "")) for r in rows], "lon": [pf(r.get("lon", "")) for r in rows]})
    X = np.array([[pf(r.get(c, "")) for c in feat_cols] for r in rows], dtype=np.float32)
    targets = a.targets or [f"NMF{i}" for i in range(1, a.k + 1)]
    Y = np.array([[pf(r.get(t, "")) for t in targets] for r in rows], dtype=float)
    return cfg, df, X, Y, targets


def run_edna(args, schemes_out, head_out, oof_out):
    with zipfile.ZipFile(EDNA_BUNDLE) as z:
        emeta = pd.read_csv(z.open("metadata.csv")); emb = np.load(z.open("embeddings.npy")).astype(np.float32)
    emeta["group_id"] = emeta["group_id"].astype(str)
    gidx = dict(zip(emeta.group_id, range(len(emeta))))
    for analysis, run_dir in EDNA_RUNS.items():
        cfg, df, Xm, Y, targets = load_edna_rows(run_dir)
        has_g = np.array([g in gidx for g in df.group_id])
        print(f"[edna] {analysis}: rows={len(df)} with_granite={has_g.sum()}", flush=True)
        E = np.zeros((len(df), emb.shape[1]), np.float32)
        E[has_g] = emb[[gidx[g] for g in df.group_id[has_g]]]
        tiles = np.array([emeta.tile_path.values[gidx[g]] if g in gidx else f"none_{i}" for i, g in enumerate(df.group_id)])
        schemes = {"random": df.event_date.values}  # original split_group_by=event_date
        for km in args.block_km:
            schemes[f"block{km:g}km"] = block_ids(df.lat, df.lon, km)
        # model variants: metadata on all rows; metadata & metadata+granite on Granite-matched subset
        variants = {"metadata_only_allrows": (np.ones(len(df), bool), Xm),
                    "metadata_only_graniterows": (has_g, Xm),
                    "metadata_plus_granite_graniterows": (has_g, np.hstack([E, Xm])),
                    "granite_only_graniterows": (has_g, E)}
        if args.variants:
            variants = {k: v for k, v in variants.items() if k in args.variants}
        else:
            variants.pop("granite_only_graniterows")
        for sname, groups in schemes.items():
            for vname, (mask, X) in variants.items():
                idx_all = np.where(mask)[0]
                fold = np.full(len(df), -1)
                fold[idx_all] = make_folds(groups[idx_all], args.n_folds, args.seed)
                if vname == "metadata_only_allrows":
                    print(f"  [edna] {sname}: groups={len(np.unique(groups))} "
                          f"test-rows-with-tile-in-train={tile_overlap(fold[has_g], tiles[has_g]):.3f}", flush=True)
                for j, target in enumerate(targets):
                    y = Y[:, j]
                    oof = np.full(len(df), np.nan)
                    for k in range(args.n_folds):
                        te = np.where((fold == k) & np.isfinite(y))[0]
                        tr_all = np.where((fold != k) & (fold >= 0) & np.isfinite(y))[0]
                        tr, va = inner_val(tr_all, groups, 0.15 / 0.85, args.seed + k)
                        m = CatBoostRegressor(loss_function="RMSE", iterations=cfg["iterations"],
                                              learning_rate=cfg["learning_rate"], depth=cfg["depth"],
                                              random_seed=cfg["seed"], early_stopping_rounds=cfg["early_stopping_rounds"],
                                              verbose=False, allow_writing_files=False, thread_count=args.threads)
                        m.fit(X[tr], y[tr], eval_set=(X[va], y[va]))
                        oof[te] = m.predict(X[te])
                        schemes_out.append(dict(part="edna", analysis=analysis, scheme=sname, model=vname, target=target,
                                                fold=k, n_test=len(te), r2=float(r2_score(y[te], oof[te]))))
                    oof_out.append(pd.DataFrame(dict(part="edna", analysis=analysis, scheme=sname, model=vname,
                                                     target=target, group_id=df.group_id, observed=y, oof_pred=oof, fold=fold)))
                    if vname == "metadata_only_allrows" and not args.skip_heads:
                        ok = has_g & np.isfinite(oof)
                        resid = (oof - y)[ok]  # same convention as train_granite_nmf_metadata_residual_heads.py
                        Xs = {"granite": E[ok], "metadata": Xm[ok], "granite_plus_metadata": np.hstack([E[ok], Xm[ok]])}
                        # re-fold the Granite-matched rows under the same scheme
                        hf = make_folds(groups[ok], args.n_folds, args.seed)
                        head_out.extend(residual_heads(dict(part="edna", analysis=analysis, scheme=sname), target,
                                                       Xs, resid, hf, args.threads, args.seed))
                print(f"  [edna] {analysis} {sname} {vname} done", flush=True)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for part in (["fish", "edna"] if args.part == "all" else [args.part]):
        stage1, heads, oof = [], [], []
        (run_fish if part == "fish" else run_edna)(args, stage1, heads, oof)
        pd.DataFrame(stage1).to_csv(args.out_dir / f"{part}{args.tag}_stage1_fold_metrics.csv", index=False)
        pd.DataFrame(heads).to_csv(args.out_dir / f"{part}{args.tag}_residual_head_metrics.csv", index=False)
        pd.concat(oof).to_csv(args.out_dir / f"{part}{args.tag}_oof_predictions.csv.gz", index=False)
    (args.out_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
