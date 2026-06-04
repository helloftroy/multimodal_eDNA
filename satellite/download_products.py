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
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from auth import env_access_token, get_access_token, ssl_context, DOWNLOAD_BASE_URL

CATALOGUE_CSV = Path(__file__).resolve().parent / "granite_data" / "catalogue.csv"
LOG_CSV = Path(__file__).resolve().parent / "granite_data" / "download_log.csv"
PRODUCTS_DIR = Path(__file__).resolve().parent / "granite_data" / "products"


def main() -> None:
    args = parse_args()
    rows, selected_olci, total_olci = read_catalogue(
        args.only_type,
        args.limit_olci_pairs,
        args.olci_start,
    )

    if args.limit:
        rows = rows[: args.limit]

    to_download = [r for r in rows if not Path(r["download_path"]).exists()]
    already_done = len(rows) - len(to_download)
    print(f"{len(rows)} products in catalogue ({already_done} already on disk, {len(to_download)} to download)")
    if selected_olci:
        first = args.olci_start + 1
        last = args.olci_start + selected_olci
        print(f"OLCI batch: {first}-{last} of {total_olci}")

    if not to_download:
        print("Nothing to download.")
        return

    token = None
    log_rows: list[dict] = []

    for i, row in enumerate(to_download, start=1):
        dest = Path(row["download_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[download {i}/{len(to_download)} | remaining {len(to_download) - i}] "
            f"{row['product_name']}",
            flush=True,
        )
        ok, token, error = download_with_retries(row["product_id"], dest, token, args)
        if ok:
            size_mb = dest.stat().st_size / 1_048_576
            print(f"  saved ({size_mb:.1f} MB)")
            log_rows.append({**row, "status": "ok", "error": ""})
        else:
            print(f"  FAILED: {error}")
            log_rows.append({**row, "status": "error", "error": error})

    append_log(log_rows)
    ok = sum(1 for r in log_rows if r["status"] == "ok")
    print(f"\n{ok}/{len(log_rows)} downloaded successfully. Log: {LOG_CSV}")


def download_product(product_id: str, dest: Path, token: str, timeout: float) -> None:
    url = f"{DOWNLOAD_BASE_URL}({product_id})/$value"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as resp, \
                dest.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def download_with_retries(
    product_id: str,
    dest: Path,
    token: str | None,
    args: argparse.Namespace,
) -> tuple[bool, str | None, str]:
    error = ""
    env_token = env_access_token()
    for attempt in range(1, args.download_retries + 1):
        try:
            if token is None or attempt > 1:
                if env_token:
                    print("  using CDSE_ACCESS_TOKEN from environment", flush=True)
                    token = env_token
                else:
                    print(
                        f"  requesting fresh CDSE token "
                        f"(method={os.getenv('CDSE_TOKEN_METHOD', 'urllib')}, "
                        f"timeout={os.getenv('CDSE_TOKEN_TIMEOUT', '300')}s)",
                        flush=True,
                    )
                    try:
                        token = get_access_token()
                    except Exception as exc:
                        raise RuntimeError(f"token request failed: {exc}") from exc
                    print("  acquired fresh CDSE token", flush=True)
            print(f"  starting product download with timeout={args.timeout:g}s", flush=True)
            download_product(product_id, dest, token, args.timeout)
            return True, token, ""
        except Exception as exc:
            error = str(exc)
            print(f"  download attempt {attempt}/{args.download_retries} failed: {error}")
            token = None
            if dest.exists():
                dest.unlink()
            if attempt < args.download_retries:
                time.sleep(args.retry_sleep)
    return False, token, error


def read_catalogue(
    only_type: str | None,
    limit_olci_pairs: int | None,
    olci_start: int,
) -> tuple[list[dict], int, int]:
    with CATALOGUE_CSV.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    for row in all_rows:
        row["download_path"] = str(local_download_path(row))
    rows = all_rows
    if rows and "download" in rows[0]:
        rows = [r for r in rows if r["download"].lower() == "yes"]
    total_olci = sum(1 for r in rows if r["product_type"] == "OL_2_WFR")
    selected_olci = 0
    if limit_olci_pairs:
        rows, selected_olci = limit_to_olci_pairs(rows, olci_start, limit_olci_pairs)
    if only_type:
        rows = [r for r in rows if r["product_type"] == only_type]
    return rows, selected_olci, total_olci


def local_download_path(row: dict) -> Path:
    return PRODUCTS_DIR / f"{row['product_name']}.zip"


def limit_to_olci_pairs(rows: list[dict], start: int, limit: int) -> tuple[list[dict], int]:
    by_id = {r["product_id"]: r for r in rows}
    selected_ids: set[str] = set()
    selected_rows: list[dict] = []
    selected_olci = 0

    olci_rows = [r for r in rows if r["product_type"] == "OL_2_WFR"]
    for row in olci_rows[start: start + limit]:
        selected_rows.append(row)
        selected_ids.add(row["product_id"])
        selected_olci += 1

        paired_id = row.get("paired_product_id", "")
        if paired_id and paired_id in by_id and paired_id not in selected_ids:
            selected_rows.append(by_id[paired_id])
            selected_ids.add(paired_id)

    return selected_rows, selected_olci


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
    p.add_argument(
        "--olci-start",
        type=int,
        default=0,
        help="Zero-based OLCI pair offset for batched download/extract runs.",
    )
    p.add_argument("--download-retries", type=int, default=4)
    p.add_argument("--retry-sleep", type=float, default=10.0)
    p.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Socket timeout per CDSE download attempt, in seconds.",
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
