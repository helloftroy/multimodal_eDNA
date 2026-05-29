#!/usr/bin/env python3
"""Download unique OLCI products needed for the tree-model manifest."""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.error
import urllib.request
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "satellite"))

from auth import DOWNLOAD_BASE_URL, get_access_token, ssl_context  # noqa: E402


MANIFEST_CSV = Path(__file__).resolve().parent / "data" / "tree_fwc_fim_olci_manifest.csv"
PRODUCTS_DIR = Path(__file__).resolve().parent / "products"


def main() -> None:
    args = parse_args()
    rows = unique_products(args.manifest_csv)
    if args.limit:
        rows = rows[: args.limit]

    to_download = [row for row in rows if not product_path(row["product_name"], args.products_dir).exists()]
    print(f"Unique OLCI products in manifest: {len(rows):,}")
    print(f"Already downloaded: {len(rows) - len(to_download):,}")
    print(f"To download: {len(to_download):,}")
    if not to_download:
        return

    token = get_access_token()
    args.products_dir.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(to_download, start=1):
        dest = product_path(row["product_name"], args.products_dir)
        print(f"[{i}/{len(to_download)}] {row['product_name']}", flush=True)
        try:
            download_product(row["product_id"], dest, token)
            print(f"  saved {dest.stat().st_size / 1_048_576:.1f} MB")
        except Exception as exc:
            print(f"  FAILED: {exc}")
            if dest.exists() and dest.stat().st_size == 0:
                dest.unlink()


def unique_products(manifest_csv: Path) -> list[dict[str, str]]:
    seen = set()
    products = []
    with manifest_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            product_id = row["product_id"]
            if product_id in seen:
                continue
            seen.add(product_id)
            products.append({
                "product_id": product_id,
                "product_name": row["product_name"],
            })
    return products


def product_path(product_name: str, products_dir: Path) -> Path:
    return products_dir / f"{product_name}.zip"


def download_product(product_id: str, dest: Path, token: str) -> None:
    url = f"{DOWNLOAD_BASE_URL}({product_id})/$value"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=300, context=ssl_context()) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    finally:
        if tmp.exists():
            tmp.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--products-dir", type=Path, default=PRODUCTS_DIR)
    parser.add_argument("--limit", type=int, help="Download only first N unique products for testing.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
