#!/usr/bin/env python3
"""Build a metadata-only eDNA ecology manifest.

This is the Stage 1 table for metadata-to-ecology models. It intentionally
does not match eDNA samples to satellite tiles. The output keeps fish-compatible
metadata aliases so the trained ecology model can later be applied to fish
manifests with the same feature code.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LATENT_ROOTS = [
    SCRIPT_DIR,
    PROJECT_DIR / "eDNA_data_sources" / "processed" / "latent_spaces",
    PROJECT_DIR / "eDNA" / "processed" / "latent_spaces",
    REPO_DIR / "eDNA" / "processed" / "latent_spaces",
]
DEFAULT_OUT = SCRIPT_DIR / "edna_ecology_metadata_manifest.csv"
PHYS_TARGETS = [
    "phys_temp",
    "phys_sal",
    "phys_o2_ctd",
    "phys_nh4",
    "phys_po4",
    "phys_no3_no2",
    "phys_no3",
    "phys_no2",
    "phys_si",
    "phys_chl",
    "phys_pheo",
]
PC_TARGETS = [f"PC{i}" for i in range(1, 21)]
PASS_THROUGH_COLUMNS = [
    "group_id",
    "keyfield",
    "eventDateZulu",
    "materialSampleID",
    "cruise_id",
    "expedition_id",
    "line_id",
    "line_name",
    "station",
    "depth_category",
    "minimumDepthInMeters",
    "maximumDepthInMeters",
    "tot_depth_water_col",
    "replicate_count",
    "sample_names",
    "physiochem_matched",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]


def main() -> None:
    args = parse_args()
    scores_csv = args.edna_scores or default_scores_path(args.assay, args.transform)
    source_rows = read_csv(scores_csv)
    out_rows = []
    for row in source_rows:
        try:
            event_time = parse_utc(row[args.time_column])
            lat = float(row[args.lat_column])
            lon = float(row[args.lon_column])
        except (KeyError, ValueError):
            continue
        event_id = row.get("group_id") or row.get("keyfield") or f"{event_time:%Y%m%dT%H%M%S}_{lat:.5f}_{lon:.5f}"
        out = {
            "tile_path": "",
            "tile_date": "",
            "tile_lat": "",
            "tile_lon": "",
            "edna_event_id": event_id,
            "edna_time": event_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "edna_lat": f"{lat:.6f}",
            "edna_lon": f"{lon:.6f}",
            "fish_event_id": event_id,
            "fish_time": event_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_lat": f"{lat:.6f}",
            "fish_lon": f"{lon:.6f}",
            "match_day_gap": "",
            "match_distance_km": "",
            "assay": args.assay,
            "transform": args.transform,
        }
        for col in PASS_THROUGH_COLUMNS:
            if col in row:
                out[col] = row.get(col, "")
        for col in PHYS_TARGETS + PC_TARGETS:
            if col in row:
                out[col] = row.get(col, "")
        out_rows.append(out)

    if not out_rows:
        raise SystemExit(f"No usable eDNA rows found in {scores_csv}")
    write_csv(args.out_csv, out_rows)
    print(f"Rows: {len(out_rows):,}", flush=True)
    print(f"Wrote metadata-only eDNA ecology manifest: {args.out_csv}", flush=True)


def default_scores_path(assay: str, transform: str) -> Path:
    filename = f"{assay}_{transform}_pca_scores.csv"
    for root in DEFAULT_LATENT_ROOTS:
        candidate = root / filename
        if candidate.exists():
            return candidate
    return DEFAULT_LATENT_ROOTS[0] / filename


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


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay", choices=["16s", "18s"], default="16s")
    parser.add_argument("--transform", choices=["hellinger", "clr"], default="hellinger")
    parser.add_argument("--edna-scores", type=Path, help="Optional explicit eDNA PCA score table.")
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--time-column", default="eventDateZulu")
    parser.add_argument("--lat-column", default="lat")
    parser.add_argument("--lon-column", default="lon")
    return parser.parse_args()


if __name__ == "__main__":
    main()
