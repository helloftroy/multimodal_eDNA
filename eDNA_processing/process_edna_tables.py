#!/usr/bin/env python3
"""Prepare SEUS-MBON eDNA tables and sample QC summaries.

The raw Tourmaline tables are feature-by-sample. This script reads them in a
streaming pass, joins sample metadata, computes per-sample read depth/richness
QC, and can write a sample-by-ASV dense matrix.

For practical downstream modeling, the default output is:
  * one metadata + QC CSV per assay
  * one ASV ID list per assay

Use --write-transposed to also write a dense sample-by-ASV TSV.gz. That file is
large, so it is optional.

Use --write-collapsed-keyfield to filter low-quality sample rows, sum replicate
samples by keyfield, and write a smaller keyfield-by-ASV relative-abundance
table.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from pathlib import Path

import numpy as np


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
EDNA_DIR = PROJECT_DIR / "eDNA"
OUT_DIR = EDNA_DIR / "processed"

ASSAYS = {
    "16S": {
        "table": EDNA_DIR / "seusmbon_P01to41_16S_full_table.tsv",
        "metadata": EDNA_DIR / "seusmbon_16S_metadata.tsv",
        "taxonomy": EDNA_DIR / "seusmbon_P01to41_16S_taxonomy.tsv",
    },
    "18S": {
        "table": EDNA_DIR / "seusmbon_P01to41_18S_full_table.tsv",
        "metadata": EDNA_DIR / "seusmbon_18S_metadata.tsv",
        "taxonomy": EDNA_DIR / "seusmbon_P01to41_18S_taxonomy.tsv",
    },
}

METADATA_KEEP_COLUMNS = [
    "samp_name",
    "assay_name",
    "keyfield",
    "samp_category",
    "neg_cont_type",
    "pos_cont_type",
    "materialSampleID",
    "sample_replicate",
    "eventDateZulu",
    "depth_category",
    "station",
    "minimumDepthInMeters",
    "maximumDepthInMeters",
    "tot_depth_water_col",
    "input_read_count",
    "concentration",
    "concentration_unit",
]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    assays = list(ASSAYS) if args.assay == "all" else [args.assay]
    for assay in assays:
        print(f"\n=== {assay} ===", flush=True)
        process_assay(assay, ASSAYS[assay], args)


def process_assay(assay: str, paths: dict[str, Path], args: argparse.Namespace) -> None:
    metadata = load_metadata(paths["metadata"])
    sample_names, asv_ids, total_reads, richness, matrix_path = scan_feature_table(
        paths["table"],
        args.out_dir,
        assay,
        args.write_transposed,
    )

    metadata_rows = build_metadata_qc_rows(metadata, sample_names, total_reads, richness)
    metadata_out = args.out_dir / f"{assay}_sample_metadata_qc.csv"
    write_metadata_qc(metadata_rows, metadata_out)

    asv_out = args.out_dir / f"{assay}_asv_ids.txt"
    write_lines(asv_ids, asv_out)

    if args.write_transposed and matrix_path is not None:
        transposed_out = args.out_dir / f"{assay}_sample_by_asv.tsv.gz"
        write_transposed_tsv(matrix_path, sample_names, asv_ids, transposed_out)
        matrix_path.unlink(missing_ok=True)
        print(f"Wrote transposed dense table: {transposed_out}", flush=True)

    if args.write_collapsed_keyfield:
        collapsed_samples, collapsed_metadata = select_samples_for_collapse(
            metadata_rows,
            args.min_reads,
            args.min_richness,
        )
        matrix_path = write_collapsed_keyfield_matrix(
            paths["table"],
            args.out_dir,
            assay,
            sample_names,
            asv_ids,
            collapsed_samples,
            collapsed_metadata,
            args.normalization,
            args.min_keyfield_prevalence,
        )
        matrix_path.unlink(missing_ok=True)

    summarize_qc(assay, metadata_rows)
    print(f"Wrote metadata/QC: {metadata_out}", flush=True)
    print(f"Wrote ASV IDs: {asv_out}", flush=True)


def load_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return {row["samp_name"]: row for row in csv.DictReader(f, delimiter="\t")}


def scan_feature_table(
    table_path: Path,
    out_dir: Path,
    assay: str,
    write_matrix: bool,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, Path | None]:
    with table_path.open(newline="", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        sample_names = header[1:]
        n_samples = len(sample_names)

        asv_ids = []
        total_reads = np.zeros(n_samples, dtype=np.float64)
        richness = np.zeros(n_samples, dtype=np.int32)
        matrix = None
        matrix_path = None

        if write_matrix:
            n_asvs = count_data_rows(table_path)
            matrix_path = out_dir / f"{assay}_sample_by_asv.float32.memmap"
            matrix = np.memmap(matrix_path, dtype="float32", mode="w+", shape=(n_samples, n_asvs))
            print(f"Allocated temporary matrix: {matrix_path} ({n_samples:,} samples x {n_asvs:,} ASVs)", flush=True)

        for asv_idx, row in enumerate(reader):
            if not row:
                continue
            asv_id = row[0]
            values = np.asarray(row[1:], dtype=np.float64)
            asv_ids.append(asv_id)
            total_reads += values
            richness += values > 0
            if matrix is not None:
                matrix[:, asv_idx] = values.astype("float32")
            if (asv_idx + 1) % 25_000 == 0:
                print(f"  scanned {asv_idx + 1:,} ASVs", flush=True)

        if matrix is not None:
            matrix.flush()
            del matrix

    return sample_names, asv_ids, total_reads, richness, matrix_path


def count_data_rows(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1


def build_metadata_qc_rows(
    metadata: dict[str, dict[str, str]],
    sample_names: list[str],
    total_reads: np.ndarray,
    richness: np.ndarray,
) -> list[dict[str, str]]:
    rows = []
    for i, sample_name in enumerate(sample_names):
        meta = metadata.get(sample_name, {})
        lat, lon = corrected_lat_lon(meta)
        row = {col: meta.get(col, "") for col in METADATA_KEEP_COLUMNS}
        row.update({
            "samp_name": sample_name,
            "lat": format_float(lat),
            "lon": format_float(lon),
            "total_reads_table": str(int(round(float(total_reads[i])))),
            "asv_richness": str(int(richness[i])),
            "is_biological_sample": "yes" if is_biological_sample(meta) else "no",
            "has_usable_location_time": "yes" if usable_location_time(meta, lat, lon) else "no",
        })
        rows.append(row)
    return rows


def corrected_lat_lon(meta: dict[str, str]) -> tuple[float, float]:
    # These metadata files appear to have latitude/longitude values swapped:
    # decimalLongitude contains Florida latitudes and decimalLatitude contains longitudes.
    lat = parse_float(meta.get("decimalLongitude", ""))
    lon = parse_float(meta.get("decimalLatitude", ""))
    return lat, lon


def is_biological_sample(meta: dict[str, str]) -> bool:
    return (
        meta.get("samp_category") == "sample"
        and meta.get("neg_cont_type") == "not applicable"
        and meta.get("pos_cont_type") == "not applicable"
    )


def usable_location_time(meta: dict[str, str], lat: float, lon: float) -> bool:
    return (
        is_biological_sample(meta)
        and meta.get("keyfield", "") not in ("", "not applicable")
        and math.isfinite(lat)
        and math.isfinite(lon)
        and meta.get("eventDateZulu", "") not in ("", "not applicable")
    )


def write_metadata_qc(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames = [
        "samp_name",
        "keyfield",
        "lat",
        "lon",
        "eventDateZulu",
        "station",
        "depth_category",
        "sample_replicate",
        "materialSampleID",
        "samp_category",
        "neg_cont_type",
        "pos_cont_type",
        "is_biological_sample",
        "has_usable_location_time",
        "total_reads_table",
        "asv_richness",
        "input_read_count",
        "minimumDepthInMeters",
        "maximumDepthInMeters",
        "tot_depth_water_col",
        "concentration",
        "concentration_unit",
        "assay_name",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_transposed_tsv(matrix_path: Path, sample_names: list[str], asv_ids: list[str], path: Path) -> None:
    matrix = np.memmap(matrix_path, dtype="float32", mode="r", shape=(len(sample_names), len(asv_ids)))
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["samp_name", *asv_ids])
        for i, sample_name in enumerate(sample_names):
            values = matrix[i, :]
            writer.writerow([sample_name, *format_count_values(values)])
            if (i + 1) % 250 == 0:
                print(f"  wrote {i + 1:,} transposed sample rows", flush=True)


def select_samples_for_collapse(
    metadata_rows: list[dict[str, str]],
    min_reads: int,
    min_richness: int,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    selected = []
    by_keyfield: dict[str, dict[str, str]] = {}
    for row in metadata_rows:
        if row["has_usable_location_time"] != "yes":
            continue
        if int(row["total_reads_table"]) < min_reads:
            continue
        if int(row["asv_richness"]) < min_richness:
            continue
        selected.append(row)

        keyfield = row["keyfield"]
        meta = by_keyfield.setdefault(
            keyfield,
            {
                "keyfield": keyfield,
                "lat": row["lat"],
                "lon": row["lon"],
                "eventDateZulu": row["eventDateZulu"],
                "station": row["station"],
                "depth_category": row["depth_category"],
                "minimumDepthInMeters": row["minimumDepthInMeters"],
                "maximumDepthInMeters": row["maximumDepthInMeters"],
                "tot_depth_water_col": row["tot_depth_water_col"],
                "replicate_count": "0",
                "sample_names": "",
                "total_reads_sum": "0",
                "richness_min": row["asv_richness"],
                "richness_max": row["asv_richness"],
            },
        )
        sample_names = [name for name in meta["sample_names"].split(";") if name]
        sample_names.append(row["samp_name"])
        meta["sample_names"] = ";".join(sample_names)
        meta["replicate_count"] = str(int(meta["replicate_count"]) + 1)
        meta["total_reads_sum"] = str(int(meta["total_reads_sum"]) + int(row["total_reads_table"]))
        meta["richness_min"] = str(min(int(meta["richness_min"]), int(row["asv_richness"])))
        meta["richness_max"] = str(max(int(meta["richness_max"]), int(row["asv_richness"])))

    return selected, by_keyfield


def write_collapsed_keyfield_matrix(
    table_path: Path,
    out_dir: Path,
    assay: str,
    sample_names: list[str],
    asv_ids: list[str],
    selected_samples: list[dict[str, str]],
    collapsed_metadata: dict[str, dict[str, str]],
    normalization: str,
    min_keyfield_prevalence: int,
) -> Path:
    if not selected_samples:
        raise SystemExit("No samples passed collapse filters.")

    sample_index = {sample_name: i for i, sample_name in enumerate(sample_names)}
    keyfields = sorted(collapsed_metadata)
    keyfield_index = {keyfield: i for i, keyfield in enumerate(keyfields)}
    selected_indices = np.asarray([sample_index[row["samp_name"]] for row in selected_samples], dtype=np.int32)
    selected_keyfield_indices = np.asarray([keyfield_index[row["keyfield"]] for row in selected_samples], dtype=np.int32)

    matrix_path = out_dir / f"{assay}_keyfield_by_asv.raw.float32.memmap"
    matrix = np.memmap(matrix_path, dtype="float32", mode="w+", shape=(len(keyfields), len(asv_ids)))

    print(
        f"Collapsing {len(selected_samples):,} filtered samples into "
        f"{len(keyfields):,} keyfields ({normalization})",
        flush=True,
    )
    with table_path.open(newline="", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for asv_idx, row in enumerate(reader):
            values = np.asarray(row[1:], dtype=np.float64)
            collapsed = np.bincount(
                selected_keyfield_indices,
                weights=values[selected_indices],
                minlength=len(keyfields),
            )
            matrix[:, asv_idx] = collapsed.astype("float32")
            if (asv_idx + 1) % 25_000 == 0:
                print(f"  collapsed {asv_idx + 1:,} ASVs", flush=True)
    matrix.flush()

    metadata_out = out_dir / f"{assay}_keyfield_metadata_filtered.csv"
    write_collapsed_metadata(collapsed_metadata, keyfields, matrix, metadata_out)

    kept_asv_ids, keep_mask = prevalence_filter_asvs(matrix, asv_ids, min_keyfield_prevalence)
    kept_asv_out = out_dir / f"{assay}_asv_ids_prevalence_ge{min_keyfield_prevalence}.txt"
    write_lines(kept_asv_ids, kept_asv_out)
    print(
        f"Keeping {len(kept_asv_ids):,}/{len(asv_ids):,} ASVs "
        f"present in >= {min_keyfield_prevalence} keyfield events",
        flush=True,
    )

    if normalization == "relative":
        table_out = out_dir / f"{assay}_keyfield_by_asv_relative.tsv.gz"
    elif normalization == "cpm":
        table_out = out_dir / f"{assay}_keyfield_by_asv_cpm.tsv.gz"
    else:
        table_out = out_dir / f"{assay}_keyfield_by_asv_raw_counts.tsv.gz"
    write_keyfield_by_asv_table(matrix, keyfields, kept_asv_ids, keep_mask, table_out, normalization)

    print(f"Wrote collapsed metadata: {metadata_out}", flush=True)
    print(f"Wrote kept ASV IDs: {kept_asv_out}", flush=True)
    print(f"Wrote collapsed ASV table: {table_out}", flush=True)
    return matrix_path


def prevalence_filter_asvs(
    matrix: np.memmap,
    asv_ids: list[str],
    min_keyfield_prevalence: int,
) -> tuple[list[str], np.ndarray]:
    prevalence = np.sum(matrix > 0, axis=0)
    keep_mask = np.asarray(prevalence >= min_keyfield_prevalence)
    kept_asv_ids = [asv_id for asv_id, keep in zip(asv_ids, keep_mask) if keep]
    return kept_asv_ids, keep_mask


def write_collapsed_metadata(
    metadata: dict[str, dict[str, str]],
    keyfields: list[str],
    matrix: np.memmap,
    path: Path,
) -> None:
    fieldnames = [
        "keyfield",
        "lat",
        "lon",
        "eventDateZulu",
        "station",
        "depth_category",
        "minimumDepthInMeters",
        "maximumDepthInMeters",
        "tot_depth_water_col",
        "replicate_count",
        "sample_names",
        "total_reads_sum",
        "collapsed_total_reads",
        "collapsed_asv_richness",
        "richness_min",
        "richness_max",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, keyfield in enumerate(keyfields):
            row = dict(metadata[keyfield])
            values = matrix[i, :]
            row["collapsed_total_reads"] = str(int(round(float(np.sum(values)))))
            row["collapsed_asv_richness"] = str(int(np.sum(values > 0)))
            writer.writerow(row)


def write_keyfield_by_asv_table(
    matrix: np.memmap,
    keyfields: list[str],
    asv_ids: list[str],
    keep_mask: np.ndarray,
    path: Path,
    normalization: str,
) -> None:
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["keyfield", *asv_ids])
        for i, keyfield in enumerate(keyfields):
            values = np.asarray(matrix[i, keep_mask], dtype=np.float64)
            total = float(np.sum(values))
            if normalization == "relative":
                out_values = values / total if total > 0 else values
            elif normalization == "cpm":
                out_values = values * 1_000_000.0 / total if total > 0 else values
            else:
                out_values = values
            writer.writerow([keyfield, *format_count_values(out_values)])
            if (i + 1) % 100 == 0:
                print(f"  wrote {i + 1:,} collapsed keyfield rows", flush=True)


def format_count_values(values: np.ndarray):
    for value in values:
        if value == 0:
            yield "0"
        elif float(value).is_integer():
            yield str(int(value))
        else:
            yield f"{float(value):.8g}"


def summarize_qc(assay: str, rows: list[dict[str, str]]) -> None:
    biological = [row for row in rows if row["is_biological_sample"] == "yes"]
    usable = [row for row in biological if row["has_usable_location_time"] == "yes"]
    totals = np.asarray([float(row["total_reads_table"]) for row in usable], dtype=np.float64)
    richness = np.asarray([float(row["asv_richness"]) for row in usable], dtype=np.float64)
    unique_keyfields = {row["keyfield"] for row in usable if row["keyfield"]}

    print(f"Sample columns: {len(rows):,}")
    print(f"Biological samples: {len(biological):,}")
    print(f"Biological samples with usable lat/lon/time: {len(usable):,}")
    print(f"Unique usable keyfields: {len(unique_keyfields):,}")
    print_metric_summary("total reads", totals)
    print_metric_summary("ASV richness", richness)

    for threshold in [1_000, 5_000, 10_000]:
        count = int(np.sum(totals < threshold))
        print(f"  total reads < {threshold:,}: {count:,} ({pct(count, len(totals)):.1f}%)")
    for threshold in [50, 100, 200, 500]:
        count = int(np.sum(richness < threshold))
        print(f"  ASV richness < {threshold:,}: {count:,} ({pct(count, len(richness)):.1f}%)")

    combined = int(np.sum((totals < 5_000) | (richness < 50)))
    print(f"  selected low-quality filter (reads < 5,000 OR richness < 50): {combined:,} ({pct(combined, len(totals)):.1f}%)")


def print_metric_summary(label: str, values: np.ndarray) -> None:
    quantiles = np.percentile(values, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    print(
        f"{label}: min/p01/p05/p25/median/p75/p95/p99/max = "
        + " / ".join(format_float(value) for value in quantiles)
    )


def pct(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


def write_lines(values: list[str], path: Path) -> None:
    with path.open("w") as f:
        for value in values:
            f.write(f"{value}\n")


def parse_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def format_float(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:.8g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay", choices=["all", "16S", "18S"], default="all")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--write-transposed",
        action="store_true",
        help="Also write a large dense sample-by-ASV TSV.gz.",
    )
    parser.add_argument(
        "--write-collapsed-keyfield",
        action="store_true",
        help="Write filtered replicate-collapsed keyfield-by-ASV table.",
    )
    parser.add_argument("--min-reads", type=int, default=5_000)
    parser.add_argument("--min-richness", type=int, default=50)
    parser.add_argument(
        "--min-keyfield-prevalence",
        type=int,
        default=5,
        help="Keep ASV columns present in at least this many collapsed keyfield events.",
    )
    parser.add_argument("--normalization", choices=["relative", "cpm", "none"], default="relative")
    return parser.parse_args()


if __name__ == "__main__":
    main()
