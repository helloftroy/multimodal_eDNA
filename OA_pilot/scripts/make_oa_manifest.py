"""Split the OA surface samples into (a) ones that can reuse existing Granite embeddings and
(b) ones that need new Sentinel-3 tiles, and write the site/sample manifests for (b).

Existing embeddings checked (2026-12-17):
  * biogoship_granite_kegg FAIRe set (data/faire/embeddings_sst_l4/): 53 GOMECC-4 eDNA stations
    (site_OA_GOMECC4_2021_*), fixed + advected tiles within +/-3 days, OSTIA-filled SST (the
    project's standard since R12). Same pipeline as the new run below, so the two are comparable.
  * biogoship_granite_kegg Bio-GO-SHIP + external sets: no Gulf of Mexico samples in 2017 or 2021.
  * multimodal_eDNA grid tiles (eDNA_processing/edna_granite_tile_index.csv, 574k tiles):
    23.8-28.5 N, 85-79.9 W, has Sep-Oct 2021 but not Jul-Aug 2017. These are 42x42 grid tiles cut by a
    different extractor (satellite/extract_tiles.py) and only the eDNA-matched ones were embedded, so
    they are not reused: mixing the two tilers would confound the test.

An OA sample reuses a FAIRe site when it is within --max-km and --max-hours of it.
Everything else becomes a site of the new set 'oa_gomecc' (fixed position only).

Writes
  OA_pilot/data/reuse_faire_matches.csv              oa_id -> FAIRe site_id
  OA_pilot/cluster/manifests/oa_gomecc/biogoship_sites.csv    sites to tile on the cluster
  OA_pilot/cluster/manifests/oa_gomecc/biogoship_samples.csv  one row per OA sample of those sites

  python OA_pilot/scripts/make_oa_manifest.py --bgs-root ../biogoship_granite_kegg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SAMPLE_FIELDS = ["sample_id", "biosample", "collection_time_utc", "lat", "lon", "assay", "cruise_code", "section",
                 "depth_m", "sample_method", "expocode", "ocean", "temperature_c", "phosphate_umol_kg",
                 "nitrate_nitrite_umol_l", "site_id"]
EXPOCODE = {"GOMECC3": "33RO20170718", "GOMECC4": "33RO20210913"}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--oa-csv", type=Path, default=HERE / "data" / "oa_surface.csv")
    p.add_argument("--bgs-root", type=Path, default=HERE.parents[1] / "biogoship_granite_kegg")
    p.add_argument("--max-km", type=float, default=2.0)
    p.add_argument("--max-hours", type=float, default=6.0)
    p.add_argument("--out-dir", type=Path, default=HERE / "cluster" / "manifests" / "oa_gomecc")
    a = p.parse_args()

    oa = pd.read_csv(a.oa_csv)
    oa["t"] = pd.to_datetime(oa["time_utc"], utc=True)
    tiles = pd.read_csv(a.bgs_root / "data/faire/embeddings_sst_l4/tile_embeddings.csv")
    have = set(tiles.loc[tiles["position"] == "fixed", "site_id"])
    fs = pd.read_csv(a.bgs_root / "data/faire/manifests/biogoship_sites.csv")
    fs = fs[fs["site_id"].isin(have)].reset_index(drop=True)
    fs["t"] = pd.to_datetime(fs["time_utc"], utc=True)
    print(f"FAIRe sites with fixed sst_l4 embeddings: {len(fs)} ({fs['section'].value_counts().to_dict()})")

    d = haversine_km(oa["lat"].values[:, None], oa["lon"].values[:, None], fs["lat"].values[None], fs["lon"].values[None])
    h = np.abs((oa["t"].values[:, None] - fs["t"].values[None]) / np.timedelta64(1, "h"))
    ok = (d <= a.max_km) & (h <= a.max_hours)
    score = np.where(ok, d + h, np.inf)
    best = score.argmin(axis=1)
    hit = np.isfinite(score[np.arange(len(oa)), best])
    reuse = pd.DataFrame({
        "oa_id": oa["oa_id"][hit].values,
        "faire_site_id": fs["site_id"].values[best[hit]],
        "distance_km": d[np.arange(len(oa)), best][hit].round(3),
        "hours": h[np.arange(len(oa)), best][hit].round(2),
    })
    reuse_path = HERE / "data" / "reuse_faire_matches.csv"
    reuse.to_csv(reuse_path, index=False)
    print(f"Reuse existing FAIRe embeddings: {len(reuse)} OA samples -> {reuse['faire_site_id'].nunique()} sites ({reuse_path})")

    new = oa[~hit].copy()
    # one site per distinct (minute, ~10 m position); UW and CTD rarely coincide but dedupe anyway
    new["key"] = new["t"].dt.strftime("%Y%m%d%H%M") + "_" + new["lat"].round(4).astype(str) + "_" + new["lon"].round(4).astype(str)
    keys = new.drop_duplicates("key").reset_index(drop=True)
    keys["site_id"] = "site_OA_" + keys["oa_id"]
    new = new.merge(keys[["key", "site_id"]], on="key")
    sites = (new.groupby("site_id")
             .agg(time_utc=("time_utc", "first"), lat=("lat", "first"), lon=("lon", "first"), section=("cruise", "first"),
                  n_samples=("oa_id", "size"), sample_ids=("oa_id", ";".join))
             .reset_index())
    sites["n_metagenome_samples"] = 0
    sites = sites[["site_id", "time_utc", "lat", "lon", "section", "n_samples", "n_metagenome_samples", "sample_ids"]]
    samples = pd.DataFrame({
        "sample_id": new["oa_id"], "biosample": "", "collection_time_utc": new["time_utc"], "lat": new["lat"],
        "lon": new["lon"], "assay": "OA", "cruise_code": new["cruise"], "section": new["cruise"],
        "depth_m": new["depth_m"], "sample_method": np.where(new["type"] == "UW", "underway", "ctd"),
        "expocode": new["cruise"].map(EXPOCODE), "ocean": "Gulf of Mexico", "temperature_c": new["temp_c"],
        "phosphate_umol_kg": new["phosphate_umol_kg"], "nitrate_nitrite_umol_l": "", "site_id": new["site_id"],
    })[SAMPLE_FIELDS]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sites.to_csv(a.out_dir / "biogoship_sites.csv", index=False)
    samples.to_csv(a.out_dir / "biogoship_samples.csv", index=False)
    print(f"New tiles needed: {len(samples)} OA samples at {len(sites)} sites -> {a.out_dir}")
    print(new.groupby(["cruise", "type"]).size().to_string())
    days = pd.to_datetime(sites["time_utc"]).dt.date
    print(f"Distinct sampling days: {days.nunique()} ({days.min()} .. {days.max()})")


if __name__ == "__main__":
    main()
