#!/usr/bin/env python3
"""Create K-specific eDNA NMF Granite manifests from a tile-matched base.

This is the cheap path after run_granite_edna_ecology_prepare.sbatch has
already matched eDNA rows to Granite tiles. It reuses all tile/match/metadata
columns from the base manifest, removes any stale NMF columns, then joins a
K-specific NMF score table by group_id.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    args = parse_args()
    base_rows = read_csv(args.base_manifest)
    score_rows = read_csv(args.nmf_scores)
    if not base_rows:
        raise SystemExit(f"Base manifest is empty: {args.base_manifest}")
    if not score_rows:
        raise SystemExit(f"NMF score table is empty: {args.nmf_scores}")
    if "group_id" not in base_rows[0] or "group_id" not in score_rows[0]:
        raise SystemExit("Base manifest and NMF score table must both contain group_id.")

    score_cols = resolve_score_columns(score_rows[0], args.k)
    scores_by_group = {row.get("group_id", ""): row for row in score_rows if row.get("group_id", "")}
    out_rows = []
    matched = 0
    for row in base_rows:
        clean = {key: value for key, value in row.items() if not is_nmf_column(key)}
        score = scores_by_group.get(row.get("group_id", ""))
        if score is None:
            continue
        for idx, col in enumerate(score_cols, start=1):
            clean[f"NMF{idx}"] = score.get(col, "")
        out_rows.append(clean)
        matched += 1

    if not out_rows:
        raise SystemExit(f"No base manifest rows matched NMF scores by group_id: {args.base_manifest} / {args.nmf_scores}")
    write_csv(args.out_csv, out_rows)
    print(
        f"Wrote {args.out_csv}: rows={len(out_rows):,}, k={args.k}, "
        f"matched={matched:,}/{len(base_rows):,}, scores={args.nmf_scores}",
        flush=True,
    )


def resolve_score_columns(header: dict[str, str], k: int) -> list[str]:
    zero_based = [f"nmf_{i}" for i in range(k)]
    if all(col in header for col in zero_based):
        return zero_based
    one_based = [f"NMF{i}" for i in range(1, k + 1)]
    if all(col in header for col in one_based):
        return one_based
    # Current Hellinger NMF exports normally use NMF1..NMFk, but accept any
    # first k numeric-looking NMF-prefixed columns as a last resort.
    candidates = [col for col in header if col.lower().startswith("nmf")]
    if len(candidates) >= k:
        return candidates[:k]
    raise SystemExit(f"Could not find {k} NMF columns in score table.")


def is_nmf_column(name: str) -> bool:
    lower = name.lower()
    if lower.startswith("nmf_"):
        return True
    if lower.startswith("nmf") and lower[3:].isdigit():
        return True
    return False


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(col for row in rows for col in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--nmf-scores", type=Path, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
