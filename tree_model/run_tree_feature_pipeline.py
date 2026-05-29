#!/usr/bin/env python3
"""Stream OLCI product downloads into one CatBoost-ready feature table.

For each unique OLCI product in the manifest:
  1. download the product if needed
  2. extract all fish-event feature rows for that product
  3. append rows to one CSV table
  4. delete the zip and extracted .SEN3 folder by default

This keeps local/scratch disk usage bounded while building one combined table.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace


THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parents[0]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_DIR / "satellite"))

from auth import get_access_token  # noqa: E402
from download_tree_products import download_product, product_path  # noqa: E402
from extract_tree_features import (  # noqa: E402
    OUT_CSV,
    PRODUCTS_DIR,
    WINDOW_SIZE,
    group_by_product,
    load_manifest,
    process_product,
    write_features,
)
from make_tree_manifest import OUT_CSV as MANIFEST_CSV  # noqa: E402


LOG_CSV = THIS_DIR / "data" / "tree_pipeline_completed_products.csv"


def main() -> None:
    args = parse_args()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.products_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for path in [args.out_csv, args.log_csv]:
            if path.exists():
                path.unlink()

    rows = load_manifest(args.manifest_csv)
    if args.limit_rows:
        rows = rows[: args.limit_rows]

    grouped = group_by_product(rows)
    product_items = list(grouped.items())
    if args.limit_products:
        product_items = product_items[: args.limit_products]

    completed = load_completed(args.log_csv)
    token = None
    wrote_header = args.out_csv.exists() and args.out_csv.stat().st_size > 0

    print(f"Manifest rows considered: {len(rows):,}")
    print(f"Unique products considered: {len(product_items):,}")
    print(f"Already completed products: {len(completed):,}")
    print(f"Output table: {args.out_csv}")

    for i, (product_name, product_rows) in enumerate(product_items, start=1):
        if product_name in completed:
            print(f"[{i}/{len(product_items)}] already completed: {product_name}")
            continue

        zip_path = product_path(product_name, args.products_dir)
        if not zip_path.exists():
            if token is None:
                token = get_access_token()
            product_id = product_rows[0]["product_id"]
            print(f"[{i}/{len(product_items)}] downloading {product_name}", flush=True)
            download_product(product_id, zip_path, token)
            print(f"  saved {zip_path.stat().st_size / 1_048_576:.1f} MB")
        else:
            print(f"[{i}/{len(product_items)}] using existing {product_name}")

        extract_args = SimpleNamespace(
            products_dir=args.products_dir,
            window_size=args.window_size,
            search_degrees=args.search_degrees,
            keep_products=args.keep_products,
        )
        feature_rows = process_product(product_name, product_rows, extract_args)
        append_features(feature_rows, args.out_csv, wrote_header)
        wrote_header = True
        append_completed(args.log_csv, product_name, len(product_rows), len(feature_rows))
        print(f"  appended {len(feature_rows):,}/{len(product_rows):,} rows")

    print(f"Done. Combined table: {args.out_csv}")


def append_features(rows: list[dict[str, str]], out_csv: Path, header_already_written: bool) -> None:
    if not rows:
        return
    if header_already_written:
        with out_csv.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writerows(rows)
    else:
        write_features(rows, out_csv)


def load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {row["product_name"] for row in csv.DictReader(f)}


def append_completed(path: Path, product_name: str, manifest_rows: int, feature_rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["product_name", "manifest_rows", "feature_rows"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow({
            "product_name": product_name,
            "manifest_rows": manifest_rows,
            "feature_rows": feature_rows,
        })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--products-dir", type=Path, default=PRODUCTS_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--log-csv", type=Path, default=LOG_CSV)
    parser.add_argument("--limit-products", type=int, help="Only process first N products for testing.")
    parser.add_argument("--limit-rows", type=int, help="Only use first N manifest rows for testing.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--search-degrees", type=float, default=0.08)
    parser.add_argument("--keep-products", action="store_true", help="Keep zips/SEN3 after extraction.")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing output/log before starting.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
