#!/usr/bin/env python3
"""Combine GF, FWC FIM, and CRCP Granite fish manifests for CatBoost screens."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from train_granite_fish_head import MANIFEST_NON_TARGET_COLUMNS, infer_manifest_target_columns
except ModuleNotFoundError:
    from fish.train_granite_fish_head import MANIFEST_NON_TARGET_COLUMNS, infer_manifest_target_columns


DEFAULT_INPUTS = [
    ("gf", Path("gf_maxn_top10_granite_manifest.csv")),
    ("fwc_fim", Path("fwc_fim_top10_granite_manifest.csv")),
    ("crcp", Path("crcp_top10_granite_manifest.csv")),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        nargs=2,
        metavar=("DATASET", "CSV"),
        help="Dataset label and manifest CSV path. May be repeated.",
    )
    parser.add_argument("--out-csv", type=Path, default=Path("combined_top10_granite_manifest.csv"))
    parser.add_argument("--target-columns-out", type=Path, default=Path("combined_top10_granite_targets.txt"))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def main() -> None:
    args = parse_args()
    inputs = [(label, Path(path)) for label, path in args.input] if args.input else DEFAULT_INPUTS

    datasets = []
    all_metadata_cols: list[str] = []
    all_target_cols: list[str] = []
    for label, path in inputs:
        rows = read_csv(path)
        if not rows:
            raise ValueError(f"No rows found in {path}")
        targets = infer_manifest_target_columns(rows)
        prefixed_targets = [f"{label}__{target}" for target in targets]
        target_set = set(targets)
        metadata_cols = [col for col in rows[0] if col not in target_set and col not in all_target_cols]
        for col in metadata_cols:
            if col not in all_metadata_cols:
                all_metadata_cols.append(col)
        all_target_cols.extend(prefixed_targets)
        datasets.append(
            {
                "label": label,
                "path": path,
                "rows": rows,
                "targets": targets,
                "prefixed_targets": prefixed_targets,
            }
        )
        print(f"{label}: rows={len(rows):,} targets={len(targets)} {', '.join(prefixed_targets)}", flush=True)

    if "source_dataset" not in all_metadata_cols:
        all_metadata_cols.append("source_dataset")

    fieldnames = all_metadata_cols + all_target_cols
    combined_rows = []
    for dataset in datasets:
        label = dataset["label"]
        targets = dataset["targets"]
        prefixed_targets = dataset["prefixed_targets"]
        for row in dataset["rows"]:
            out = {col: row.get(col, "") for col in all_metadata_cols}
            out["source_dataset"] = label
            for target, prefixed_target in zip(targets, prefixed_targets):
                out[prefixed_target] = row.get(target, "")
            for target in all_target_cols:
                out.setdefault(target, "")
            combined_rows.append(out)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined_rows)
    args.target_columns_out.write_text("\n".join(all_target_cols) + "\n")

    print(f"Combined rows: {len(combined_rows):,}", flush=True)
    print(f"Combined targets: {len(all_target_cols):,}", flush=True)
    print(f"Wrote: {args.out_csv}", flush=True)
    print(f"Wrote: {args.target_columns_out}", flush=True)


if __name__ == "__main__":
    main()
