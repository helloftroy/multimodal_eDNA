#!/usr/bin/env python3
"""Stream OLCI downloads into one physiochem feature table.

For each unique OLCI product in the physiochem manifest:
  1. download the product if needed
  2. extract all physiochem sample feature rows for that product
  3. append rows to one CSV table
  4. delete the zip and extracted .SEN3 folder by default

This mirrors the fish tree-model pipeline, but keeps all physiochem outputs in
physiochem_model/data.

For rescue manifests, use --skip-rescued-samples to avoid downloading later
candidate products for samples that have already produced a good valid fraction.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace


THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parents[0]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_DIR / "satellite"))
sys.path.insert(0, str(REPO_DIR / "tree_model"))

from auth import get_access_token  # noqa: E402
from download_tree_products import download_product, product_path  # noqa: E402
from extract_physiochem_features import (  # noqa: E402
    OUT_CSV,
    PRODUCTS_DIR,
    WINDOW_SIZE,
    group_by_product,
    load_manifest,
    process_product,
    write_features,
)
from make_physiochem_manifest import OUT_CSV as MANIFEST_CSV  # noqa: E402


LOG_CSV = THIS_DIR / "data" / "physiochem_pipeline_completed_products.csv"
FAILED_CSV = THIS_DIR / "data" / "physiochem_pipeline_failed_products.csv"


def main() -> None:
    args = parse_args()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.products_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for path in [args.out_csv, args.log_csv, args.failed_csv]:
            if path.exists():
                path.unlink()

    rows = load_manifest(args.manifest_csv)
    if args.limit_rows:
        rows = rows[: args.limit_rows]

    grouped = group_by_product(rows)
    product_items = sorted_product_items_for_rescue(grouped)
    if args.limit_products:
        product_items = product_items[: args.limit_products]

    completed = load_logged_products(args.log_csv)
    failed = load_logged_products(args.failed_csv)
    rescued_samples = load_rescued_samples(args.out_csv, args.rescue_valid_column, args.rescue_min_valid_fraction)
    token = None
    wrote_header = args.out_csv.exists() and args.out_csv.stat().st_size > 0

    print(f"Manifest rows considered: {len(rows):,}")
    print(f"Unique products considered: {len(product_items):,}")
    print(f"Already completed products: {len(completed):,}")
    print(f"Previously failed products: {len(failed):,}")
    if args.skip_rescued_samples:
        print(
            f"Already rescued samples in output: {len(rescued_samples):,} "
            f"({args.rescue_valid_column} >= {args.rescue_min_valid_fraction:g})"
        )
    print(f"Output table: {args.out_csv}")

    for i, (product_name, product_rows) in enumerate(product_items, start=1):
        if product_name in completed:
            print(f"[{i}/{len(product_items)}] already completed: {product_name}")
            continue
        if product_name in failed and not args.retry_failed:
            print(f"[{i}/{len(product_items)}] previously failed, skipping: {product_name}")
            continue

        if args.skip_rescued_samples:
            before = len(product_rows)
            product_rows = [row for row in product_rows if row["sample_id"] not in rescued_samples]
            if not product_rows:
                print(f"[{i}/{len(product_items)}] all {before:,} rows already rescued, skipping: {product_name}")
                continue
            if len(product_rows) != before:
                print(f"[{i}/{len(product_items)}] {before - len(product_rows):,}/{before:,} rows already rescued")

        zip_path = product_path(product_name, args.products_dir)
        if not zip_path.exists():
            product_id = product_rows[0]["product_id"]
            print(f"[{i}/{len(product_items)}] downloading {product_name}", flush=True)
            ok, token = download_with_retries(product_id, product_name, zip_path, token, args)
            if not ok:
                append_failed(args.failed_csv, product_name, len(product_rows), "download_failed")
                continue
        else:
            print(f"[{i}/{len(product_items)}] using existing {product_name}")

        extract_args = SimpleNamespace(
            products_dir=args.products_dir,
            window_size=args.window_size,
            search_degrees=args.search_degrees,
            keep_products=args.keep_products,
        )
        try:
            feature_rows = process_product(product_name, product_rows, extract_args)
        except Exception as exc:
            print(f"  extraction FAILED: {exc}")
            append_failed(args.failed_csv, product_name, len(product_rows), f"extract_failed: {exc}")
            continue

        append_features(feature_rows, args.out_csv, wrote_header)
        wrote_header = wrote_header or bool(feature_rows)
        if args.skip_rescued_samples:
            newly_rescued = rescued_sample_ids(
                feature_rows,
                args.rescue_valid_column,
                args.rescue_min_valid_fraction,
            ) - rescued_samples
            rescued_samples.update(newly_rescued)
            if newly_rescued:
                print(f"  newly rescued samples: {len(newly_rescued):,}")
        append_completed(args.log_csv, product_name, len(product_rows), len(feature_rows))
        print(f"  appended {len(feature_rows):,}/{len(product_rows):,} rows")

    print(f"Done. Combined table: {args.out_csv}")


def sorted_product_items_for_rescue(
    grouped: dict[str, list[dict[str, str]]],
) -> list[tuple[str, list[dict[str, str]]]]:
    product_items = list(grouped.items())
    if not any("rescue_rank" in rows[0] for _, rows in product_items if rows):
        return product_items

    def key(item: tuple[str, list[dict[str, str]]]) -> tuple[int, str]:
        product_name, rows = item
        ranks = []
        for row in rows:
            try:
                ranks.append(int(row.get("rescue_rank", "999999") or 999999))
            except ValueError:
                ranks.append(999999)
        return (min(ranks) if ranks else 999999, product_name)

    return sorted(product_items, key=key)


def download_with_retries(
    product_id: str,
    product_name: str,
    zip_path: Path,
    token: str | None,
    args: argparse.Namespace,
) -> tuple[bool, str | None]:
    for attempt in range(1, args.download_retries + 1):
        try:
            if token is None or attempt > 1:
                token = get_access_token()
                print("  acquired fresh CDSE token")
            download_product(product_id, zip_path, token)
            print(f"  saved {zip_path.stat().st_size / 1_048_576:.1f} MB")
            return True, token
        except Exception as exc:
            print(f"  download attempt {attempt}/{args.download_retries} failed: {exc}")
            if zip_path.exists() and zip_path.stat().st_size == 0:
                zip_path.unlink()
            token = None
            if attempt < args.download_retries:
                time.sleep(args.retry_sleep)
    print(f"  giving up on {product_name}")
    return False, token


def append_features(rows: list[dict[str, str]], out_csv: Path, header_already_written: bool) -> None:
    if not rows:
        return
    if header_already_written:
        with out_csv.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writerows(rows)
    else:
        write_features(rows, out_csv)


def load_rescued_samples(path: Path, valid_column: str, min_valid_fraction: float) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", errors="replace") as f:
        return rescued_sample_ids(list(csv.DictReader(f)), valid_column, min_valid_fraction)


def rescued_sample_ids(
    rows: list[dict[str, str]],
    valid_column: str,
    min_valid_fraction: float,
) -> set[str]:
    rescued = set()
    for row in rows:
        try:
            valid_fraction = float(row.get(valid_column, "0") or 0)
        except ValueError:
            valid_fraction = 0.0
        if valid_fraction >= min_valid_fraction and row.get("sample_id"):
            rescued.add(row["sample_id"])
    return rescued


def load_logged_products(path: Path) -> set[str]:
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


def append_failed(path: Path, product_name: str, manifest_rows: int, error: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["product_name", "manifest_rows", "error"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow({
            "product_name": product_name,
            "manifest_rows": manifest_rows,
            "error": error,
        })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--products-dir", type=Path, default=PRODUCTS_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--log-csv", type=Path, default=LOG_CSV)
    parser.add_argument("--failed-csv", type=Path, default=FAILED_CSV)
    parser.add_argument("--limit-products", type=int, help="Only process first N products for testing.")
    parser.add_argument("--limit-rows", type=int, help="Only use first N manifest rows for testing.")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--search-degrees", type=float, default=0.08)
    parser.add_argument("--keep-products", action="store_true", help="Keep zips/SEN3 after extraction.")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing output/log before starting.")
    parser.add_argument("--download-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument("--retry-failed", action="store_true", help="Retry products listed in failed log.")
    parser.add_argument(
        "--skip-rescued-samples",
        action="store_true",
        help="For rescue manifests, skip rows for samples already rescued in the output CSV.",
    )
    parser.add_argument("--rescue-valid-column", default="valid_fraction_1x1")
    parser.add_argument("--rescue-min-valid-fraction", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    main()
