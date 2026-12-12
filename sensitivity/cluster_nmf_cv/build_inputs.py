#!/usr/bin/env python3
"""Build self-contained inputs for the cluster NMF CV (run on the Mac; output is committed to git).

Per assay, one .npz with the CV rows (Granite-matched eDNA samples; same rows as nmf_feature_block_cv.py):
  feature atoms  metadata (no gear), physchem_all, granite (512-d), owt, seascape  [+ olci if its CSV exists]
  group labels   event_date, cruise (cruise_id), block12.6km
  targets        NMF scores for every requested k, from the random-init stability reference solutions
                 (eDNA_data_sources/processed/hellinger_nmf_stability/{assay}_k{k}_reference_scores.csv);
                 for the published k (16S k7, 18S k8) the published score files are used instead
Categorical atoms (owt_class, seascape_class) are stored as strings in *_cat arrays.

  ~/miniforge3/bin/python3 multimodal_granite/sensitivity/cluster_nmf_cv/build_inputs.py --k 3 4 5 6 7 8 9 10
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SENS = HERE.parent
sys.path.insert(0, str(SENS))
import nmf_feature_block_cv as nf  # noqa: E402  (row loading, cached OWT/seascape, bundle path)
import spatial_block_sensitivity as sbs  # noqa: E402

rb = nf.rb
STAB = nf.PROJECT / "eDNA_data_sources/processed/hellinger_nmf_stability"
OLCI_CSV = SENS / "olci_raw_pooled_features.csv"


def split_cat(mat, names, cat_names):
    num = [i for i, n in enumerate(names) if n not in cat_names]
    cat = [i for i, n in enumerate(names) if n in cat_names]
    Xn = np.array([[np.nan if v is None else float(v) for v in row] for row in mat[:, num]], dtype=np.float32)
    Xc = mat[:, cat].astype(str) if cat else np.zeros((len(mat), 0), dtype="U1")
    return Xn, [names[i] for i in num], Xc, [names[i] for i in cat]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", nargs="+", type=int, required=True)
    p.add_argument("--assays", nargs="+", default=["16s", "18s"])
    a = p.parse_args()
    with zipfile.ZipFile(nf.BUNDLE) as z:
        bmeta = pd.read_csv(z.open("metadata.csv")); bemb = np.load(z.open("embeddings.npy")).astype(np.float32)
    pos = dict(zip(bmeta.group_id.astype(str), range(len(bmeta))))
    for assay in a.assays:
        cfg = dict(nf.ASSAYS[assay], assay=assay)
        rows = nf.load_rows(cfg, assay)
        ok, n1, n2 = nf.verify_row_order(rows, cfg, "NMF1")
        assert ok, "row order does not reproduce the original split; cached OWT/seascape alignment unsafe"
        gid = np.array([r["group_id"] for r in rows])
        out = dict(group_id=gid.astype("U"))
        md = rb.rows_to_matrix(rows, rb.METADATA_FEATURES).astype(np.float32)
        out.update(metadata=md, metadata_names=np.array(rb.METADATA_FEATURES, dtype="U"))
        ph = rb.rows_to_matrix(rows, rb.PHYS_ALL).astype(np.float32)
        out.update(physchem_all=ph, physchem_all_names=np.array(rb.PHYS_ALL, dtype="U"))
        out.update(granite=bemb[[pos[g] for g in gid]])
        for kind in ("owt", "seascape"):
            mat, names, cats = nf.cached_block(cfg, rows, kind)
            Xn, nn, Xc, cn = split_cat(mat, names, cats)
            out.update({kind: Xn, f"{kind}_names": np.array(nn, dtype="U"), f"{kind}_cat": Xc.astype("U"),
                        f"{kind}_cat_names": np.array(cn, dtype="U")})
        if OLCI_CSV.exists():
            o = pd.read_csv(OLCI_CSV)
            o = o[o.assay == assay].drop_duplicates("group_id").set_index("group_id")
            cols = [c for c in o.columns if c.startswith("olci_ch")]
            out.update(olci=o.loc[gid, cols].to_numpy(np.float32), olci_names=np.array(cols, dtype="U"))
        lat = np.array([rb.parse_float(r.get("lat", "")) for r in rows]); lon = np.array([rb.parse_float(r.get("lon", "")) for r in rows])
        out.update(group_event_date=np.array([rb.split_group_key(r, "event_date") for r in rows], dtype="U"),
                   group_cruise=np.array([r.get("cruise_id", "") for r in rows], dtype="U"),
                   group_block12p6km=sbs.block_ids(lat, lon, 12.6).astype("U"))
        assert (out["group_cruise"] != "").all()
        ks = []
        for k in a.k:
            # published k (16S k7, 18S k8): use the published scores (same solution, cosine 1.000 to the random-init
            # reference) so component numbering and scale match the paper and the earlier CV runs
            f = cfg["scores"] if k == cfg["k"] else STAB / f"{assay}_k{k}_reference_scores.csv"
            s = pd.read_csv(f, index_col=0)[[f"NMF{i}" for i in range(1, k + 1)]]
            missing = set(gid) - set(s.index)
            assert not missing, f"{len(missing)} CV rows missing from {f.name}"
            out[f"Y_k{k}"] = s.loc[gid].to_numpy(np.float32)
            ks.append(k)
        out["ks"] = np.array(ks)
        dest = HERE / "inputs" / f"{assay}_nmf_cv_inputs.npz"
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest, **out)
        print(f"{assay}: rows={len(gid)} k={ks} blocks={[b for b in ('metadata','physchem_all','granite','owt','seascape','olci') if b in out]} "
              f"-> {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
