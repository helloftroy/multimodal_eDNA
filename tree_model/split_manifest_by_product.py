#!/usr/bin/env python3
"""Split a manifest into product-disjoint shards for parallel extraction."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MANIFEST = DATA_DIR / "tree_fwc_fim_rescue_olci_manifest.csv"
DEFAULT_OUT_DIR = DATA_DIR / "rescue_shards"


def main() -> None:
    args = parse_args()
    rows = load_rows(args.manifest_csv)
    grouped = group_by_product(rows)
    shards = [[] for _ in range(args.shard_count)]

    products = sorted(grouped)
    for index, product_name in enumerate(products):
        shards[index % args.shard_count].extend(grouped[product_name])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for index, shard_rows in enumerate(shards, start=1):
        out_path = args.out_dir / f"{args.prefix}_{index:02d}_of_{args.shard_count:02d}.csv"
        write_rows(shard_rows, out_path, rows[0].keys() if rows else [])
        unique_products = {row["product_name"] for row in shard_rows}
        unique_events = {row["fish_event_id"] for row in shard_rows}
        print(
            f"shard {index:02d}: "
            f"{len(shard_rows):,} rows, "
            f"{len(unique_events):,} events, "
            f"{len(unique_products):,} products -> {out_path}"
        )


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def group_by_product(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["product_name"]].append(row)
    return dict(grouped)


def write_rows(rows: list[dict[str, str]], path: Path, fieldnames) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shard-count", type=int, default=4)
    parser.add_argument("--prefix", default="tree_rescue_manifest")
    return parser.parse_args()


if __name__ == "__main__":
    main()
