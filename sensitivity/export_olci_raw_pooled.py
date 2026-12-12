#!/usr/bin/env python3
"""Export the 85 'olci_raw_pooled' features (17 OLCI channels × mean/std/min/max/valid_fraction) per eDNA row.

Same computation as olci_raw_pooled_features() in eDNA_processing/run_selected_nmf_catboost_blocks.py
(nan_fill_value 0.0). Runs on Morrill where the raw tiles live; needs numpy + pandas only.

  python export_olci_raw_pooled.py --tiles-root DIR [DIR ...]   (e.g. every satellite/granite_data/tiles* folder)
Tiles are matched by file name across all roots (they are split over tiles, tiles 2, tiles 3, tiles 4).
Input: olci_export_tiles.csv (assay, group_id, tile_rel = YYYY/MM/file.npz). Output: olci_raw_pooled_features.csv.
"""
from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

FILL = 0.0


def stat(values, func):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        out = func(values, axis=(1, 2))
    return np.nan_to_num(out, nan=FILL, posinf=FILL, neginf=FILL)


def features(path):
    with np.load(path) as tile:
        data = np.asarray(tile["data"], dtype=np.float32)
        valid_mask = np.asarray(tile["valid_mask"], dtype=bool)
    valid = valid_mask[None, :, :] & np.isfinite(data)
    masked = np.where(valid, data, np.nan)
    v = np.concatenate([stat(masked, np.nanmean), stat(masked, np.nanstd), stat(masked, np.nanmin),
                        stat(masked, np.nanmax), valid.mean(axis=(1, 2))]).astype(np.float32)
    return np.nan_to_num(v, nan=FILL, posinf=FILL, neginf=FILL)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles-root", type=Path, nargs="+", required=True)
    p.add_argument("--input", type=Path, default=Path("olci_export_tiles.csv"))
    p.add_argument("--output", type=Path, default=Path("olci_raw_pooled_features.csv"))
    a = p.parse_args()
    d = pd.read_csv(a.input)
    tiles = sorted(d.tile_rel.unique())
    index = {}
    for root in a.tiles_root:
        n0 = len(index)
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".npz"):
                    index.setdefault(f, Path(dirpath) / f)
        print(f"{root}: {len(index) - n0} new .npz files indexed", flush=True)
    resolved = {t: index.get(Path(t).name) for t in tiles}
    still = [t for t, v in resolved.items() if v is None]
    print(f"{len(tiles) - len(still)}/{len(tiles)} tiles found", flush=True)
    if still:
        print("first missing:", still[:5])
        raise SystemExit(f"{len(still)} tiles missing under {[str(r) for r in a.tiles_root]}")
    feats = {}
    for i, t in enumerate(tiles):
        feats[t] = features(resolved[t])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tiles)} tiles", flush=True)
    nch = len(next(iter(feats.values()))) // 5
    names = ([f"olci_ch{c:02d}_mean" for c in range(nch)] + [f"olci_ch{c:02d}_std" for c in range(nch)]
             + [f"olci_ch{c:02d}_min" for c in range(nch)] + [f"olci_ch{c:02d}_max" for c in range(nch)]
             + [f"olci_ch{c:02d}_valid_fraction" for c in range(nch)])
    F = pd.DataFrame(np.vstack([feats[t] for t in d.tile_rel]), columns=names)
    out = pd.concat([d.reset_index(drop=True), F], axis=1)
    out.to_csv(a.output, index=False, float_format="%.7g")
    print(f"wrote {a.output}: {len(out)} rows, {len(tiles)} tiles, {len(names)} features ({nch} channels)")


if __name__ == "__main__":
    main()
