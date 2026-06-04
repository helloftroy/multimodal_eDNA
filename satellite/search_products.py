#!/usr/bin/env python3
"""Search the Copernicus catalogue for Sentinel-3 OLCI and SLSTR products.

Writes granite_data/catalogue.csv with one row per found product.

Usage:
    python search_products.py
    python search_products.py --bbox-west -82 --bbox-east -79 --bbox-south 24 --bbox-north 27
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from auth import ssl_context

CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
OUTPUT_CSV = Path(__file__).resolve().parent / "granite_data" / "catalogue.csv"

# OLCI L2 Water Full Resolution + SLSTR L2 SST
PRODUCT_PREFIXES = ("S3A_OL_2_WFR", "S3B_OL_2_WFR", "S3A_SL_2_WST", "S3B_SL_2_WST")

# Days to search per catalogue request (avoid huge result pages)
SEARCH_WINDOW_DAYS = 30
MAX_PER_REQUEST = 1000
RETRIES = 8
RETRY_BASE_SLEEP = 30.0

# Sentinel-3A routine OLCI availability begins in 2016. The end date is
# exclusive, so the dynamic default includes products up through today.
DEFAULT_START_DATE = "2016-02-16"


def main() -> None:
    args = parse_args()
    start_dt = parse_date(args.start)
    end_dt = parse_date(args.end)
    bbox = (args.bbox_west, args.bbox_south, args.bbox_east, args.bbox_north)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    all_products: list[dict] = []
    for prefix in PRODUCT_PREFIXES:
        products = search_all_windows(prefix, start_dt, end_dt, bbox)
        print(f"{prefix}: {len(products)} product(s) found")
        all_products.extend(products)

    # Deduplicate by product Id (a product can appear in overlapping windows)
    seen: set[str] = set()
    unique: list[dict] = []
    for p in all_products:
        if p["Id"] not in seen:
            seen.add(p["Id"])
            unique.append(p)

    write_catalogue(unique, bbox)
    print(f"\n{len(unique)} unique products written to {OUTPUT_CSV}")


def search_all_windows(
    prefix: str,
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
) -> list[dict]:
    """Slide a time window across the date range to avoid result-count limits."""
    products: list[dict] = []
    window_start = start
    while window_start < end:
        window_end = min(window_start + timedelta(days=SEARCH_WINDOW_DAYS), end)
        batch = search_window(prefix, window_start, window_end, bbox, args)
        products.extend(batch)
        print(
            f"  {prefix} {window_start.date()} – {window_end.date()}: {len(batch)}",
            flush=True,
        )
        window_start = window_end
    return products


def search_window(
    prefix: str,
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
    args: argparse.Namespace,
) -> list[dict]:
    products: list[dict] = []
    skip = 0
    while True:
        page = search_window_page(prefix, start, end, bbox, skip, args)
        products.extend(page)
        if len(page) < MAX_PER_REQUEST:
            return products
        skip += MAX_PER_REQUEST
        print(f"    {prefix}: paging past {skip} result(s)", flush=True)


def search_window_page(
    prefix: str,
    start: datetime,
    end: datetime,
    bbox: tuple[float, float, float, float],
    skip: int,
    args: argparse.Namespace,
) -> list[dict]:
    west, south, east, north = bbox
    polygon_wkt = (
        f"POLYGON(({west} {south},{east} {south},"
        f"{east} {north},{west} {north},{west} {south}))"
    )
    filter_text = (
        "Collection/Name eq 'SENTINEL-3' "
        f"and startswith(Name,'{prefix}') "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{polygon_wkt}') "
        f"and ContentDate/Start gt {odata_time(start)} "
        f"and ContentDate/Start lt {odata_time(end)}"
    )
    params = {
        "$filter": filter_text,
        "$orderby": "ContentDate/Start",
        "$top": str(MAX_PER_REQUEST),
        "$skip": str(skip),
        "$select": "Id,Name,S3Path,ContentDate,ContentLength,Online",
    }
    url = f"{CATALOGUE_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})

    for attempt in range(args.retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=args.timeout, context=ssl_context()) as resp:
                return json.loads(resp.read().decode("utf-8")).get("value", [])
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == args.retries:
                raise
            sleep_seconds = retry_sleep_seconds(exc, attempt, args.retry_base_sleep)
            print(
                f"    catalogue request HTTP {exc.code}; "
                f"sleeping {sleep_seconds:g}s before retry {attempt + 1}/{args.retries}",
                flush=True,
            )
            time.sleep(sleep_seconds)
    return []


def retry_sleep_seconds(exc: urllib.error.HTTPError, attempt: int, base_sleep: float) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    return min(base_sleep * (2 ** attempt), 900.0)


def write_catalogue(products: list[dict], bbox: tuple[float, float, float, float]) -> None:
    west, south, east, north = bbox
    fieldnames = [
        "product_id",
        "product_name",
        "product_type",
        "satellite",
        "start_utc",
        "end_utc",
        "s3_path",
        "size_bytes",
        "online",
        "bbox_west",
        "bbox_south",
        "bbox_east",
        "bbox_north",
        "download_path",
    ]
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in products:
            name = p["Name"]
            writer.writerow({
                "product_id": p["Id"],
                "product_name": name,
                "product_type": product_type(name),
                "satellite": satellite(name),
                "start_utc": content_date(p, "Start"),
                "end_utc": content_date(p, "End"),
                "s3_path": p.get("S3Path", ""),
                "size_bytes": p.get("ContentLength", ""),
                "online": p.get("Online", ""),
                "bbox_west": west,
                "bbox_south": south,
                "bbox_east": east,
                "bbox_north": north,
                "download_path": str(
                    Path(__file__).resolve().parent
                    / "granite_data"
                    / "products"
                    / f"{name}.zip"
                ),
            })


def product_type(name: str) -> str:
    """Return OL_2_WFR or SL_2_WST parsed from the product name."""
    parts = name.split("_")
    if len(parts) >= 4:
        return "_".join(parts[1:4])
    return ""


def satellite(name: str) -> str:
    return name[:3] if name else ""


def content_date(product: dict, key: str) -> str:
    return (product.get("ContentDate") or {}).get(key, "")


def odata_time(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        help=f"Start date YYYY-MM-DD. Default {DEFAULT_START_DATE}",
    )
    p.add_argument(
        "--end",
        default=default_end_date(),
        help="Exclusive end date YYYY-MM-DD. Default tomorrow in UTC.",
    )
    # Default bbox: CRCP reef fish footprint plus a small buffer.
    p.add_argument("--bbox-west", type=float, default=-83.2)
    p.add_argument("--bbox-east", type=float, default=-79.9)
    p.add_argument("--bbox-south", type=float, default=24.4)
    p.add_argument("--bbox-north", type=float, default=27.2)
    p.add_argument("--timeout", type=float, default=120.0, help="Catalogue request timeout in seconds.")
    p.add_argument("--retries", type=int, default=RETRIES, help="Retries per catalogue page request.")
    p.add_argument(
        "--retry-base-sleep",
        type=float,
        default=RETRY_BASE_SLEEP,
        help="Base sleep seconds for exponential backoff on HTTP 429/5xx.",
    )
    return p.parse_args()


def default_end_date() -> str:
    return (datetime.now(timezone.utc) + timedelta(days=1)).date().isoformat()


if __name__ == "__main__":
    main()
