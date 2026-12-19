"""Can Granite embeddings predict surface carbonate chemistry? Grouped CV + cross-cruise transfer.

Joins data/oa_surface_carb.csv (add_carbonate.py) to Granite tile embeddings:
  * new tiles: data/oa_gomecc_embeddings/data/external/oa_gomecc/embeddings_sst_l4/   (cluster run, 2026-12-17)
  * reused:   <bgs-root>/data/faire/embeddings_sst_l4/, via data/reuse_faire_matches.csv
Fixed-position tiles only. Per sample, --tile best (closest in time, default) or mean (mean of all
valid tiles within +/-3 days).

Feature sets
  granite      512-d Granite embedding
  raw          per-band tile mean + std (16 OLCI bands + SST), the "is Granite better than raw bands" baseline
  sst          tile SST mean + std only
  position     latitude, longitude
  granite_pos  granite + position
  insitu_ts    in-situ temperature + salinity (reference: what a perfect T/S retrieval would give)

Models: ridge (standardised, alpha by inner CV) and CatBoost (300 trees, depth 4).
Validation:
  cv        5-fold GroupKFold, groups = UTC sampling day (neighbouring underway samples share a day)
  transfer  train one cruise, test the other (2017 -> 2021 and 2021 -> 2017)
R^2 is relative to the test fold's own mean, so a model no better than the training mean scores <= 0.

  python OA_pilot/scripts/oa_predictability.py --bgs-root ../biogoship_granite_kegg
"""
from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

# Cap BLAS/OpenMP threads before numpy loads: uncapped, the runs spent ~5x more time in the kernel
# than in user code (thread over-subscription) and heated the laptop.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parents[1]
NEW = HERE / "data" / "oa_gomecc_embeddings" / "data" / "external" / "oa_gomecc" / "embeddings_sst_l4"
TARGETS = {
    "ta_umol_kg": "TA", "dic_umol_kg": "DIC", "ph_insitu": "pH in situ", "omega_ar": "Omega aragonite",
    "fco2_insitu_uatm": "fCO2 in situ", "salinity": "salinity (check)", "temp_c": "temperature (check)",
}
SETS = ["granite", "raw", "sst", "position", "granite_pos", "insitu_ts"]


def load_tiles(emb_dir: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    samples = pd.read_csv(emb_dir / "sample_embeddings.csv")
    samples = samples[samples["position"] == "fixed"]
    emb = np.load(emb_dir / "tile_embeddings.npy")
    raw = pd.read_csv(emb_dir / "tile_raw_features.csv").drop_duplicates("tile_path").set_index("tile_path")
    return samples, emb, raw


def features(oa: pd.DataFrame, bgs_root: Path, tile_mode: str) -> pd.DataFrame:
    """One row per OA sample with granite (g000..g511) and raw-band (r_*) columns."""
    rows = []
    # new tiles: sample_id == oa_id
    s, emb, raw = load_tiles(NEW)
    s = s.rename(columns={"sample_id": "oa_id"})
    pairs = [(s[["oa_id", "embedding_row", "tile_path", "is_best", "match_hour_gap"]], emb, raw)]
    # reused FAIRe GOMECC-4 sites: oa_id -> faire_site_id -> that site's tiles
    reuse = pd.read_csv(HERE / "data" / "reuse_faire_matches.csv")
    fs, femb, fraw = load_tiles(bgs_root / "data/faire/embeddings_sst_l4")
    fs = fs[fs["site_id"].isin(reuse["faire_site_id"])].drop_duplicates(["site_id", "tile_path"])
    fs = reuse.merge(fs, left_on="faire_site_id", right_on="site_id")
    pairs.append((fs[["oa_id", "embedding_row", "tile_path", "is_best", "match_hour_gap"]], femb, fraw))
    raw_cols = [c for c in raw.columns if c.endswith(("_mean", "_std"))]
    for tiles, e, r in pairs:
        for oa_id, g in tiles.groupby("oa_id"):
            if tile_mode == "best":
                g = g.loc[[g["match_hour_gap"].abs().idxmin()]]
            vec = e[g["embedding_row"].astype(int).values].mean(axis=0)
            rv = r.loc[g["tile_path"], raw_cols].mean(axis=0).values
            rows.append({"oa_id": oa_id, "n_tiles": len(g), "hour_gap": g["match_hour_gap"].abs().min(),
                         **{f"g{i:03d}": v for i, v in enumerate(vec)}, **{f"r_{c}": v for c, v in zip(raw_cols, rv)}})
    f = pd.DataFrame(rows)
    assert f["oa_id"].is_unique
    return oa.merge(f, on="oa_id", how="left")


def add_extras(df: pd.DataFrame, extras: list[str]) -> tuple[pd.DataFrame, dict]:
    """--extra NAME=PATH[:COLPREFIX]: a CSV keyed by sample_id (== oa_id). Numeric columns (only those
    starting with COLPREFIX, if given) become feature set NAME, columns x_NAME__<col>; NAME_pos adds lat/lon."""
    sets = {}
    for spec in extras:
        name, rest = spec.split("=", 1)
        path, _, prefix = rest.partition(":")
        x = pd.read_csv(path)
        cols = [c for c in x.columns if c != "sample_id" and c.startswith(prefix) and pd.api.types.is_numeric_dtype(x[c])]
        x = x[["sample_id"] + cols].rename(columns={"sample_id": "oa_id", **{c: f"x_{name}__{c}" for c in cols}})
        df = df.merge(x, on="oa_id", how="left")
        sets[name] = [f"x_{name}__{c}" for c in cols]
        sets[f"{name}_pos"] = sets[name] + ["lat", "lon"]
        print(f"Extra set {name}: {len(cols)} columns from {path}, {df[sets[name]].notna().all(axis=1).sum()} samples complete")
    return df, sets


def columns(df: pd.DataFrame, name: str, extra: dict | None = None) -> list[str]:
    if extra and name in extra:
        return extra[name]
    g = [c for c in df if c.startswith("g") and c[1:].isdigit()]
    r = [c for c in df if c.startswith("r_")]
    return {"granite": g, "raw": r, "sst": ["r_SST_mean", "r_SST_std"], "position": ["lat", "lon"],
            "granite_pos": g + ["lat", "lon"], "insitu_ts": ["temp_c", "salinity"]}[name]


def model(kind: str):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 22)))
    return CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=0, thread_count=4)


def score(y, p) -> dict:
    return {"r2": r2_score(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "spearman": spearmanr(y, p).correlation,
            "n": len(y)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bgs-root", type=Path, default=HERE.parents[1] / "biogoship_granite_kegg")
    ap.add_argument("--tile", choices=["best", "mean"], default="best")
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--models", nargs="+", default=["ridge", "catboost"])
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PATH[:COLPREFIX]",
                    help="Extra embedding table keyed by sample_id (e.g. ocean_ecology_foundation_model); repeatable.")
    ap.add_argument("--tag", default="", help="Suffix for the output file names.")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    oa = pd.read_csv(HERE / "data" / "oa_surface_carb.csv")
    df = features(oa, a.bgs_root, a.tile)
    df, extra = add_extras(df, a.extra)
    # Every feature set is scored on the same rows: keep samples complete in all requested sets.
    # (Without extras this drops samples with no Granite tile, and the reused FAIRe samples whose
    # tile_raw_features.csv copy has no SST for OSTIA-only tiles, computed before the fill.)
    need = sorted({c for fs in a.sets for c in columns(df, fs, extra)})
    gap = df[need].isna().any(axis=1)
    no_tile = gap & df["n_tiles"].isna()
    print(f"Dropping {gap.sum()} samples incomplete in the requested sets ({no_tile.sum()} of them also have no "
          f"Granite tile): {df.loc[gap, 'oa_id'].tolist()}")
    df = df[~gap].reset_index(drop=True)
    df["day"] = df["time_utc"].str[:10]
    print(f"Samples scored: {len(df)} of {len(oa)} "
          f"({df.groupby('cruise').size().to_dict()}); tile mode {a.tile}; "
          f"median |gap| {df['hour_gap'].median():.1f} h; sampling days {df['day'].nunique()}")

    results, preds = [], []
    for t in TARGETS:
        d = df[df[t].notna()].reset_index(drop=True)
        y = d[t].values
        for fs in a.sets:
            X = d[columns(d, fs, extra)].values
            for kind in a.models:
                # grouped CV by sampling day
                p = np.full(len(y), np.nan)
                for tr, te in GroupKFold(n_splits=5).split(X, y, d["day"]):
                    p[te] = model(kind).fit(X[tr], y[tr]).predict(X[te])
                results.append({"target": t, "features": fs, "model": kind, "test": "cv_day", **score(y, p)})
                preds.append(pd.DataFrame({"oa_id": d["oa_id"], "target": t, "features": fs, "model": kind,
                                           "test": "cv_day", "y": y, "pred": p}))
                # cross-cruise transfer
                for src, dst in [("GOMECC3", "GOMECC4"), ("GOMECC4", "GOMECC3")]:
                    tr, te = (d["cruise"] == src).values, (d["cruise"] == dst).values
                    pt = model(kind).fit(X[tr], y[tr]).predict(X[te])
                    results.append({"target": t, "features": fs, "model": kind, "test": f"{src[-1]}->{dst[-1]}", **score(y[te], pt)})
        print(f"  done {t}", flush=True)

    res = pd.DataFrame(results)
    tag = ("" if a.tile == "best" else f"_{a.tile}") + a.tag
    res.to_csv(a.out_dir / f"predictability{tag}.csv", index=False, float_format="%.4f")
    pd.concat(preds).to_csv(a.out_dir / f"predictions_cv{tag}.csv", index=False, float_format="%.5g")
    for test in ["cv_day", "3->4", "4->3"]:
        r = res[res["test"] == test]
        tab = r.pivot_table(index="target", columns=["model", "features"], values="r2").reindex(list(TARGETS))
        print(f"\nR^2, test = {test}\n" + tab.round(2).to_string())


if __name__ == "__main__":
    main()
