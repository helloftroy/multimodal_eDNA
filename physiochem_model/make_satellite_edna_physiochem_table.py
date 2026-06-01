#!/usr/bin/env python3
"""Join physiochem satellite features with matched eDNA relative abundances.

The physiochem satellite table uses sample_id values that match the eDNA
collapsed keyfield values. This script keeps the original physiochem CSV
unchanged and writes a new modeling table with prefixed 16S/18S ASV columns.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

DEFAULT_PHYSIOCHEM_TABLES = [
    DATA_DIR / "physiochem_training_table.csv",
    DATA_DIR / "physiochem_rescue_training_table.csv",
]
DEFAULT_EDNA_DIR = PROJECT_DIR / "eDNA" / "processed"
DEFAULT_OUTPUT = DATA_DIR / "physiochem_satellite_edna_surface_training_table.csv.gz"

ASSAYS = ("16S", "18S")


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    physiochem_rows = read_many_csv(args.physiochem_csv)
    if not physiochem_rows:
        raise SystemExit("No rows found in physiochem input CSVs.")
    physiochem_rows_read = len(physiochem_rows)
    if args.max_product_gap_days is not None:
        physiochem_rows = [
            row for row in physiochem_rows
            if abs(parse_float(row.get("product_time_gap_days", "999999"))) <= args.max_product_gap_days
        ]
    rows_after_gap_filter = len(physiochem_rows)
    physiochem_rows = choose_best_row_per_sample(physiochem_rows)
    best_rows_before_depth_filter = len(physiochem_rows)
    if args.depth_class != "all":
        physiochem_rows = [
            row for row in physiochem_rows
            if row.get("depth_class", "").lower() == args.depth_class.lower()
        ]

    wanted_keyfields = {row["sample_id"] for row in physiochem_rows if row.get("sample_id")}
    assay_tables: dict[str, AssayTable] = {}
    assay_metadata: dict[str, dict[str, dict[str, str]]] = {}

    for assay in args.assays:
        metadata = read_metadata(args.edna_dir / f"{assay}_keyfield_metadata_filtered.csv")
        overlap = wanted_keyfields & set(metadata)
        if not overlap:
            print(f"{assay}: no overlapping keyfields; skipping")
            continue

        table = read_selected_edna_table(
            args.edna_dir / f"{assay}_keyfield_by_asv_relative.tsv.gz",
            overlap,
            assay,
            args.max_asvs_per_assay,
        )
        assay_tables[assay] = table
        assay_metadata[assay] = {key: metadata[key] for key in overlap}
        print(
            f"{assay}: {len(table.rows):,} matched keyfields, "
            f"{len(table.asv_ids):,} ASV features"
        )

    if not assay_tables:
        raise SystemExit("No eDNA assay data overlapped the physiochem table.")

    output_rows = []
    for row in physiochem_rows:
        keyfield = row.get("sample_id", "")
        has_assays = [assay for assay, table in assay_tables.items() if keyfield in table.rows]
        if args.require_edna == "any" and not has_assays:
            continue
        if args.require_edna == "all" and len(has_assays) != len(assay_tables):
            continue

        out = dict(row)
        out["edna_assays_present"] = ";".join(has_assays)
        out["edna_assay_count"] = str(len(has_assays))
        for assay in args.assays:
            add_assay_metadata(out, assay, assay_metadata.get(assay, {}).get(keyfield, {}))
            add_assay_values(out, assay, assay_tables.get(assay), keyfield)
        output_rows.append(out)

    if not output_rows:
        raise SystemExit("No rows left after eDNA matching.")

    fieldnames = build_fieldnames(physiochem_rows[0], args.assays, assay_tables)
    write_csv_gz(args.output_csv, output_rows, fieldnames)
    print()
    print(f"Wrote: {args.output_csv}")
    print(f"Physiochem satellite rows read: {physiochem_rows_read:,}")
    if args.max_product_gap_days is not None:
        print(f"Rows within max product gap: {rows_after_gap_filter:,} (<= {args.max_product_gap_days:g} days)")
    print(f"Best physiochem satellite rows retained: {best_rows_before_depth_filter:,}")
    print(f"Depth filter: {args.depth_class}")
    print(f"Rows after depth filter: {len(physiochem_rows):,}")
    print(f"Rows with required eDNA match: {len(output_rows):,}")
    print(f"Columns written: {len(fieldnames):,}")


class AssayTable:
    def __init__(self, asv_ids: list[str], rows: dict[str, list[str]]):
        self.asv_ids = asv_ids
        self.rows = rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_many_csv(paths: list[Path]) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        if not path.exists():
            print(f"Skipping missing physiochem input: {path}")
            continue
        file_rows = read_csv(path)
        print(f"Read {len(file_rows):,} rows from {path}")
        rows.extend(file_rows)
    return rows


def choose_best_row_per_sample(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    best: dict[str, tuple[tuple[float, float, int], dict[str, str]]] = {}
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id", "")
        if not sample_id:
            continue
        score = row_score(row, index)
        if sample_id not in best or score > best[sample_id][0]:
            best[sample_id] = (score, row)
    return [row for _, row in best.values()]


def row_score(row: dict[str, str], index: int) -> tuple[float, float, int]:
    valid_fraction = parse_float(row.get("valid_fraction_5x5", ""))
    time_gap = abs(parse_float(row.get("product_time_gap_days", "999999")))
    # Higher valid fraction wins. For ties, choose the product closest in time.
    # The final index term makes the result deterministic.
    return (valid_fraction, -time_gap, -index)


def read_metadata(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {row["keyfield"]: row for row in csv.DictReader(f)}


def read_selected_edna_table(
    path: Path,
    keyfields: set[str],
    assay: str,
    max_asvs: int,
) -> AssayTable:
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        asv_ids = header[1:]
        rows = {
            row[0]: row[1:]
            for row in reader
            if row and row[0] in keyfields
        }

    if not rows:
        return AssayTable([], {})

    selected_indices = select_asv_indices(asv_ids, rows, max_asvs)
    selected_asvs = [asv_ids[i] for i in selected_indices]
    selected_rows = {
        keyfield: [values[i] for i in selected_indices]
        for keyfield, values in rows.items()
    }
    print(
        f"{assay}: selected top {len(selected_asvs):,} of {len(asv_ids):,} ASVs "
        f"by prevalence among matched rows"
    )
    return AssayTable(selected_asvs, selected_rows)


def select_asv_indices(asv_ids: list[str], rows: dict[str, list[str]], max_asvs: int) -> list[int]:
    if max_asvs <= 0 or max_asvs >= len(asv_ids):
        return list(range(len(asv_ids)))

    prevalence = [0] * len(asv_ids)
    abundance = [0.0] * len(asv_ids)
    for values in rows.values():
        for i, value in enumerate(values):
            numeric = parse_float(value)
            if numeric > 0:
                prevalence[i] += 1
                abundance[i] += numeric

    ranked = sorted(
        range(len(asv_ids)),
        key=lambda i: (prevalence[i], abundance[i], asv_ids[i]),
        reverse=True,
    )
    return sorted(ranked[:max_asvs])


def add_assay_metadata(out: dict[str, str], assay: str, metadata: dict[str, str]) -> None:
    prefix = assay.lower()
    keep = [
        "replicate_count",
        "collapsed_total_reads",
        "collapsed_asv_richness",
        "richness_min",
        "richness_max",
    ]
    for col in keep:
        out[f"{prefix}_{col}"] = metadata.get(col, "")


def add_assay_values(out: dict[str, str], assay: str, table: AssayTable | None, keyfield: str) -> None:
    if table is None:
        return
    values = table.rows.get(keyfield)
    if values is None:
        values = [""] * len(table.asv_ids)
    for asv_id, value in zip(table.asv_ids, values):
        out[asv_column_name(assay, asv_id)] = value


def build_fieldnames(
    physiochem_example: dict[str, str],
    assays: list[str],
    assay_tables: dict[str, AssayTable],
) -> list[str]:
    fieldnames = list(physiochem_example)
    fieldnames += ["edna_assays_present", "edna_assay_count"]
    for assay in assays:
        prefix = assay.lower()
        fieldnames += [
            f"{prefix}_replicate_count",
            f"{prefix}_collapsed_total_reads",
            f"{prefix}_collapsed_asv_richness",
            f"{prefix}_richness_min",
            f"{prefix}_richness_max",
        ]
        table = assay_tables.get(assay)
        if table is not None:
            fieldnames += [asv_column_name(assay, asv_id) for asv_id in table.asv_ids]
    return fieldnames


def asv_column_name(assay: str, asv_id: str) -> str:
    return f"{assay.lower()}_asv_{asv_id}"


def write_csv_gz(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(parsed):
        return 0.0
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physiochem-csv",
        type=Path,
        nargs="+",
        default=DEFAULT_PHYSIOCHEM_TABLES,
        help="One or more satellite physiochem feature tables. Duplicate sample_id rows are collapsed to the best row.",
    )
    parser.add_argument("--edna-dir", type=Path, default=DEFAULT_EDNA_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--assays", nargs="+", choices=ASSAYS, default=list(ASSAYS))
    parser.add_argument(
        "--max-product-gap-days",
        type=float,
        default=6.0,
        help="Only consider product/sample matches within this many absolute days.",
    )
    parser.add_argument(
        "--depth-class",
        choices=["Surface", "Bottom", "Mid", "all"],
        default="Surface",
        help="Keep only this physiochem depth class before joining eDNA. Use 'all' to retain every depth.",
    )
    parser.add_argument(
        "--max-asvs-per-assay",
        type=int,
        default=1000,
        help="Keep the top N ASVs per assay by prevalence among matched rows. Use 0 to keep all ASVs.",
    )
    parser.add_argument(
        "--require-edna",
        choices=["any", "all"],
        default="any",
        help="Whether a physiochem row needs any assay or every requested assay present.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
