#!/usr/bin/env python3
"""Quick QA checks for Granite-ready Sentinel-3 tile .npz files.

This is intentionally lightweight: it streams over tiles, checks shapes and
metadata, and prints summary statistics without loading the whole archive into
memory.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


TILES_DIR = Path(__file__).resolve().parent / "granite_data" / "tiles"
EXPECTED_SHAPE = (17, 42, 42)
CHANNEL_NAMES = [
    "Oa01", "Oa02", "Oa03", "Oa04", "Oa05", "Oa06", "Oa07", "Oa08",
    "Oa09", "Oa10", "Oa11", "Oa12", "Oa16", "Oa17", "Oa18", "Oa21", "SST",
]


def main() -> None:
    args = parse_args()
    paths = sorted(args.tiles_dir.rglob("*.npz"))
    if args.limit:
        paths = paths[: args.limit]

    if not paths:
        raise SystemExit(f"No .npz tiles found under {args.tiles_dir}")

    stats = init_stats()
    examples: dict[str, list[str]] = {
        "bad_shape": [],
        "bad_mask": [],
        "outside_bbox": [],
        "all_nan_channel": [],
        "all_zero_channel": [],
        "read_error": [],
    }

    for i, path in enumerate(paths, start=1):
        if i % args.progress_every == 0:
            print(f"checked {i:,}/{len(paths):,} tiles", flush=True)
        check_one_tile(path, args, stats, examples)

    print_summary(paths, stats, examples, args)


def init_stats() -> dict:
    return {
        "read_ok": 0,
        "read_error": 0,
        "bad_shape": 0,
        "bad_mask": 0,
        "outside_bbox": 0,
        "valid_fracs": [],
        "sst_finite_fracs": [],
        "lat_values": [],
        "lon_values": [],
        "dates": [],
        "granules": Counter(),
        "channel_count": np.zeros(17, dtype=np.int64),
        "channel_finite_count": np.zeros(17, dtype=np.int64),
        "channel_sum": np.zeros(17, dtype=np.float64),
        "channel_sumsq": np.zeros(17, dtype=np.float64),
        "all_nan_channels": Counter(),
        "all_zero_channels": Counter(),
    }


def check_one_tile(path: Path, args: argparse.Namespace, stats: dict, examples: dict[str, list[str]]) -> None:
    try:
        with np.load(path, allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
            valid_mask = z["valid_mask"].astype(bool)
            date = scalar_to_str(z["date"])
            lat = float(z["lat_center"])
            lon = float(z["lon_center"])
            granule = scalar_to_str(z["granule_id"])
    except Exception as exc:
        stats["read_error"] += 1
        add_example(examples, "read_error", f"{path}: {exc}")
        return

    stats["read_ok"] += 1

    if data.shape != EXPECTED_SHAPE:
        stats["bad_shape"] += 1
        add_example(examples, "bad_shape", f"{path}: {data.shape}")
        return

    if valid_mask.shape != EXPECTED_SHAPE[1:]:
        stats["bad_mask"] += 1
        add_example(examples, "bad_mask", f"{path}: {valid_mask.shape}")
        return

    if not (args.bbox_south <= lat <= args.bbox_north and args.bbox_west <= lon <= args.bbox_east):
        stats["outside_bbox"] += 1
        add_example(examples, "outside_bbox", f"{path}: lat={lat:.5f}, lon={lon:.5f}")

    stats["valid_fracs"].append(float(valid_mask.mean()))
    stats["sst_finite_fracs"].append(float(np.isfinite(data[-1]).mean()))
    stats["lat_values"].append(lat)
    stats["lon_values"].append(lon)
    stats["dates"].append(parse_date(date))
    stats["granules"][granule] += 1

    finite = np.isfinite(data)
    finite_counts = finite.reshape(17, -1).sum(axis=1)
    stats["channel_count"] += data.shape[1] * data.shape[2]
    stats["channel_finite_count"] += finite_counts

    safe = np.where(finite, data, 0.0).reshape(17, -1)
    stats["channel_sum"] += safe.sum(axis=1)
    stats["channel_sumsq"] += (safe * safe).sum(axis=1)

    for idx, name in enumerate(CHANNEL_NAMES):
        channel = data[idx]
        channel_finite = np.isfinite(channel)
        if not channel_finite.any():
            stats["all_nan_channels"][name] += 1
            add_example(examples, "all_nan_channel", f"{path}: {name}")
        elif np.all(channel[channel_finite] == 0):
            stats["all_zero_channels"][name] += 1
            add_example(examples, "all_zero_channel", f"{path}: {name}")


def print_summary(paths: list[Path], stats: dict, examples: dict[str, list[str]], args: argparse.Namespace) -> None:
    print("\nTile QA summary")
    print(f"tiles scanned: {len(paths):,}")
    print(f"read ok: {stats['read_ok']:,}")
    print(f"read errors: {stats['read_error']:,}")
    print(f"bad data shape: {stats['bad_shape']:,}")
    print(f"bad valid_mask shape: {stats['bad_mask']:,}")
    print(f"outside bbox: {stats['outside_bbox']:,}")
    print(f"unique granules: {len(stats['granules']):,}")

    if stats["dates"]:
        print(f"date range: {min(stats['dates']).date()} to {max(stats['dates']).date()}")
    print(f"lat range: {summarize(stats['lat_values'])}")
    print(f"lon range: {summarize(stats['lon_values'])}")
    print(f"valid fraction min/median/max: {summarize(stats['valid_fracs'])}")
    print(f"SST finite fraction min/median/max: {summarize(stats['sst_finite_fracs'])}")
    print(f"tiles with SST fully finite: {sum(1 for x in stats['sst_finite_fracs'] if x == 1.0):,}")
    print(f"tiles with no finite SST: {sum(1 for x in stats['sst_finite_fracs'] if x == 0.0):,}")

    print("\nPer-channel normalized summaries")
    print("channel,finite_pct,mean,std,all_nan_tiles,all_zero_tiles")
    for idx, name in enumerate(CHANNEL_NAMES):
        finite_n = int(stats["channel_finite_count"][idx])
        total_n = int(stats["channel_count"][idx])
        mean = stats["channel_sum"][idx] / finite_n if finite_n else math.nan
        var = stats["channel_sumsq"][idx] / finite_n - mean * mean if finite_n else math.nan
        std = math.sqrt(max(var, 0.0)) if finite_n else math.nan
        finite_pct = 100 * finite_n / total_n if total_n else 0.0
        print(
            f"{name},{finite_pct:.2f},{mean:.4f},{std:.4f},"
            f"{stats['all_nan_channels'][name]},{stats['all_zero_channels'][name]}"
        )

    print_examples(examples)

    if args.write_csv:
        write_channel_summary(args.write_csv, stats)
        print(f"\nWrote channel summary: {args.write_csv}")


def write_channel_summary(path: Path, stats: dict) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["channel", "finite_pct", "mean", "std", "all_nan_tiles", "all_zero_tiles"],
        )
        writer.writeheader()
        for idx, name in enumerate(CHANNEL_NAMES):
            finite_n = int(stats["channel_finite_count"][idx])
            total_n = int(stats["channel_count"][idx])
            mean = stats["channel_sum"][idx] / finite_n if finite_n else math.nan
            var = stats["channel_sumsq"][idx] / finite_n - mean * mean if finite_n else math.nan
            writer.writerow({
                "channel": name,
                "finite_pct": f"{100 * finite_n / total_n if total_n else 0.0:.2f}",
                "mean": f"{mean:.6g}",
                "std": f"{math.sqrt(max(var, 0.0)) if finite_n else math.nan:.6g}",
                "all_nan_tiles": stats["all_nan_channels"][name],
                "all_zero_tiles": stats["all_zero_channels"][name],
            })


def print_examples(examples: dict[str, list[str]]) -> None:
    print("\nExample issues")
    for key, rows in examples.items():
        if not rows:
            continue
        print(f"{key}:")
        for row in rows:
            print(f"  {row}")


def summarize(values: list[float]) -> str:
    clean = [v for v in values if math.isfinite(v)]
    if not clean:
        return "NA"
    arr = np.array(clean, dtype=np.float64)
    return f"{float(arr.min()):.4f}/{float(np.median(arr)):.4f}/{float(arr.max()):.4f}"


def scalar_to_str(value: np.ndarray) -> str:
    raw = value.item()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


def parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def add_example(examples: dict[str, list[str]], key: str, value: str) -> None:
    if len(examples[key]) < 5:
        examples[key].append(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles-dir", type=Path, default=TILES_DIR)
    parser.add_argument("--limit", type=int, help="Only scan first N tiles.")
    parser.add_argument("--bbox-west", type=float, default=-83.2)
    parser.add_argument("--bbox-east", type=float, default=-79.9)
    parser.add_argument("--bbox-south", type=float, default=24.4)
    parser.add_argument("--bbox-north", type=float, default=27.2)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument(
        "--write-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "granite_data" / "tile_channel_summary.csv",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
