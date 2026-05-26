#!/usr/bin/env python3
"""Download Sentinel-3 products listed in granite_data/catalogue.csv.

Skips products already downloaded. Writes download progress to
granite_data/download_log.csv.

Usage:
    python download_products.py
    python download_products.py --only-type OL_2_WFR
    python download_products.py --limit 10
"""

from __future__ import annotations

import argparse
import csv
import urllib.error
import urllib.request
from pathlib import Path

from auth import get_access_token, ssl_context, DOWNLOAD_BASE_URL

CATALOGUE_CSV = Path(__file__).resolve().parent / "granite_data" / "catalogue.csv"
LOG_CSV = Path(__file__).resolve().parent / "granite_data" / "download_log.csv"
PRODUCTS_DIR = Path(__file__).resolve().parent / "granite_data" / "products"


def main() -> None:
    args = parse_args()
    rows = read_catalogue(args.only_type, args.limit_olci_pairs)

    if args.limit:
        rows = rows[: args.limit]

    to_download = [r for r in rows if not Path(r["download_path"]).exists()]
    already_done = len(rows) - len(to_download)
    print(f"{len(rows)} products in catalogue ({already_done} already on disk, {len(to_download)} to download)")

    if not to_download:
        print("Nothing to download.")
        return

    token = get_access_token()
    log_rows: list[dict] = []

    for i, row in enumerate(to_download, start=1):
        dest = Path(row["download_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(to_download)}] {row['product_name']}", flush=True)
        try:
            download_product(row["product_id"], dest, token)
            size_mb = dest.stat().st_size / 1_048_576
            print(f"  saved ({size_mb:.1f} MB)")
            log_rows.append({**row, "status": "ok", "error": ""})
        except Exception as exc:
            print(f"  FAILED: {exc}")
            log_rows.append({**row, "status": "error", "error": str(exc)})
            if dest.exists() and dest.stat().st_size == 0:
                dest.unlink()

    append_log(log_rows)
    ok = sum(1 for r in log_rows if r["status"] == "ok")
    print(f"\n{ok}/{len(log_rows)} downloaded successfully. Log: {LOG_CSV}")


def download_product(product_id: str, dest: Path, token: str) -> None:
    url = f"{DOWNLOAD_BASE_URL}({product_id})/$value"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=300, context=ssl_context()) as resp, \
                dest.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def read_catalogue(only_type: str | None, limit_olci_pairs: int | None) -> list[dict]:
    with CATALOGUE_CSV.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    for row in all_rows:
        row["download_path"] = str(local_download_path(row))
    rows = all_rows
    if rows and "download" in rows[0]:
        rows = [r for r in rows if r["download"].lower() == "yes"]
    if limit_olci_pairs:
        rows = limit_to_olci_pairs(rows, limit_olci_pairs)
    if only_type:
        rows = [r for r in rows if r["product_type"] == only_type]
    return rows


def local_download_path(row: dict) -> Path:
    return PRODUCTS_DIR / f"{row['product_name']}.zip"


def limit_to_olci_pairs(rows: list[dict], limit: int) -> list[dict]:
    by_id = {r["product_id"]: r for r in rows}
    selected_ids: set[str] = set()
    selected_rows: list[dict] = []

    for row in rows:
        if row["product_type"] != "OL_2_WFR":
            continue
        selected_rows.append(row)
        selected_ids.add(row["product_id"])

        paired_id = row.get("paired_product_id", "")
        if paired_id and paired_id in by_id and paired_id not in selected_ids:
            selected_rows.append(by_id[paired_id])
            selected_ids.add(paired_id)

        if sum(1 for r in selected_rows if r["product_type"] == "OL_2_WFR") >= limit:
            break

    return selected_rows


def append_log(rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    write_header = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only-type",
        choices=["OL_2_WFR", "SL_2_WST"],
        help="Download only OLCI or only SLSTR products.",
    )
    p.add_argument("--limit", type=int, help="Maximum number of products to download.")
    p.add_argument(
        "--limit-olci-pairs",
        type=int,
        help="Download the first N OLCI products plus their paired SST products.",
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
