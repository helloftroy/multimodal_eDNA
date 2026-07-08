#!/usr/bin/env python3
"""Run selected CatBoost feature-block screens for chosen eDNA NMF models."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import eDNA_processing.train_catboost_granite_edna_ecology as granite_models  # noqa: E402


EDNA_ROOT = PROJECT_DIR / "eDNA_data_sources"
DEFAULT_OUT_DIR = EDNA_ROOT / "processed" / "catboost_nmf_feature_block_runs"
DEFAULT_MANIFEST = REPO_DIR / "eDNA_processing" / "edna_granite_physchem_manifest.csv"
DEFAULT_EMBEDDING_DIR = DEFAULT_OUT_DIR / "embedding_cache"

METADATA_FEATURES = [
    "lat",
    "lon",
    "event_dayofyear_sin",
    "event_dayofyear_cos",
    "event_year",
    "sample_depth_m",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]
PHYS_ALL = [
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
PHYS_REDUCED = [
    "phys_temp",
    "phys_sal",
    "phys_po4",
    "phys_si",
    "phys_chl",
    "phys_pheo",
]
FEATURE_BLOCKS = (
    "metadata_no_gear",
    "metadata_with_gear",
    "physchem_all",
    "physchem_reduced",
    "granite",
)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.embedding_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv(args.manifest_csv)
    rows = [dict(row) for row in rows if row.get("assay", args.assay) == args.assay and row.get("transform", args.transform) == args.transform]
    apply_path_replacements(rows, args.replace_path_prefix)
    rows = merge_scores(rows, read_csv(args.nmf_scores))
    add_legacy_feature_aliases(rows)
    add_gear(rows, args.raw_metadata_tsv)
    rows = [row for row in rows if all(Path(row.get("tile_path", "")).exists() for _ in [0])]
    rows = [row for row in rows if any(row.get(f"NMF{i}", "").strip() for i in range(1, args.k + 1))]
    if "granite" in args.feature_blocks and args.embeddings_bundle:
        rows = filter_rows_to_embedding_bundle(rows, args.embeddings_bundle)
    if not rows:
        raise SystemExit("No usable rows after manifest/score merge.")
    for idx, row in enumerate(rows):
        row["_row_index"] = str(idx)

    train_rows, val_rows, test_rows, split_info = split_grouped_random(
        rows,
        args.split_group_by,
        args.val_fraction,
        args.test_fraction,
        args.seed,
    )
    target_cols = args.targets or [f"NMF{i}" for i in range(1, args.k + 1)]

    screen_rows = []
    for block in args.feature_blocks:
        run_rows = run_feature_block(args, block, rows, train_rows, val_rows, test_rows, target_cols, split_info)
        screen_rows.extend(run_rows)

    comparison_path = args.out_dir / f"{args.assay}_hellinger_nmf_k{args.k}_selected_feature_blocks_{timestamp()}.csv"
    write_csv(
        comparison_path,
        screen_rows,
        [
            "assay",
            "k",
            "feature_block",
            "target",
            "train_rows",
            "val_rows",
            "test_rows",
            "best_iteration",
            "val_r2",
            "test_r2",
            "val_rmse",
            "test_rmse",
            "run_dir",
        ],
    )
    print(f"\nWrote selected feature-block comparison: {comparison_path}", flush=True)


def run_feature_block(
    args: argparse.Namespace,
    block: str,
    rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    target_cols: list[str],
    split_info: dict[str, Any],
) -> list[dict[str, Any]]:
    run_dir = args.out_dir / f"{args.assay}_hellinger_nmf_k{args.k}_{block}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    x, feature_names, cat_features = build_features(args, block, rows, run_dir)
    cat_indices = [feature_names.index(col) for col in cat_features]

    write_lines(run_dir / "feature_names.txt", [f"{name}{' categorical' if name in cat_features else ''}" for name in feature_names])
    save_json(run_dir / "split_info.json", split_info)
    save_json(
        run_dir / "config.json",
        {
            "assay": args.assay,
            "k": args.k,
            "feature_block": block,
            "targets": target_cols,
            "manifest_csv": str(args.manifest_csv),
            "nmf_scores": str(args.nmf_scores),
            "raw_metadata_tsv": str(args.raw_metadata_tsv),
            "feature_names": feature_names,
            "categorical_features": cat_features,
        },
    )

    print(f"\n=== {args.assay.upper()} NMF K={args.k}: {block} ===", flush=True)
    print(f"Rows: {len(rows):,}", flush=True)
    print(f"Features: {len(feature_names):,}", flush=True)
    print(f"Categorical features: {cat_features}", flush=True)
    print(f"Run dir: {run_dir}", flush=True)

    cb = import_catboost()
    all_metrics: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for target in target_cols:
        train_idx = row_indices(rows_with_target(train_rows, target))
        val_idx = row_indices(rows_with_target(val_rows, target))
        test_idx = row_indices(rows_with_target(test_rows, target))
        if len(train_idx) < args.min_train_rows or len(val_idx) < args.min_eval_rows:
            print(f"Skipping {target}: train={len(train_idx)} val={len(val_idx)}", flush=True)
            continue
        model, metrics = train_target(cb, args, target, rows, x, feature_names, cat_indices, train_idx, val_idx, test_idx)
        model.save_model(run_dir / f"{target}.cbm")
        save_feature_importance(model, feature_names, run_dir / f"{target}_feature_importance.csv")
        write_predictions(run_dir / f"{target}_predictions.csv", cb, model, rows, x, feature_names, cat_indices, target, train_idx, val_idx, test_idx)
        all_metrics[target] = metrics
        summary_rows.append(summary_row(args, block, target, len(train_idx), len(val_idx), len(test_idx), metrics, run_dir))
        print(
            f"{target}: val_r2={format_metric(metrics['validation']['r2'])} "
            f"test_r2={format_metric(metrics.get('test', {}).get('r2'))}",
            flush=True,
        )

    save_json(run_dir / "metrics.json", all_metrics)
    write_csv(
        run_dir / "summary.csv",
        summary_rows,
        [
            "assay",
            "k",
            "feature_block",
            "target",
            "train_rows",
            "val_rows",
            "test_rows",
            "best_iteration",
            "val_r2",
            "test_r2",
            "val_rmse",
            "test_rmse",
            "run_dir",
        ],
    )
    return summary_rows


def build_features(args: argparse.Namespace, block: str, rows: list[dict[str, str]], run_dir: Path) -> tuple[np.ndarray, list[str], list[str]]:
    if block == "metadata_no_gear":
        return rows_to_matrix(rows, METADATA_FEATURES), list(METADATA_FEATURES), []
    if block == "metadata_with_gear":
        features = [*METADATA_FEATURES, "gear"]
        return rows_to_matrix(rows, features), features, ["gear"]
    if block == "physchem_all":
        return rows_to_matrix(rows, PHYS_ALL), list(PHYS_ALL), []
    if block == "physchem_reduced":
        return rows_to_matrix(rows, PHYS_REDUCED), list(PHYS_REDUCED), []
    if block == "granite":
        if args.embeddings_bundle:
            embeddings = load_bundle_embeddings_for_rows(args.embeddings_bundle, rows)
            return embeddings.astype(np.float32), [f"granite_pooled_{idx:03d}" for idx in range(embeddings.shape[1])], []
        embeddings_path = args.embeddings_npy or args.embedding_dir / f"{args.assay}_{args.transform}_granite_pooled_embeddings.npy"
        granite_args = argparse.Namespace(
            feature_mode="satellite",
            embeddings_npy=embeddings_path if embeddings_path.exists() else None,
            save_embeddings_npy=embeddings_path,
            out_dir=run_dir,
            model_name=args.model_name,
            local_files_only=args.local_files_only,
            device=args.device,
            embedding_batch_size=args.embedding_batch_size,
            nan_fill_value=args.nan_fill_value,
        )
        embeddings = granite_models.load_or_extract_embeddings(granite_args, rows)
        return embeddings.astype(np.float32), [f"granite_pooled_{idx:03d}" for idx in range(embeddings.shape[1])], []
    raise ValueError(block)


def rows_to_matrix(rows: list[dict[str, str]], features: list[str]) -> np.ndarray:
    matrix = []
    for row in rows:
        values = []
        for feature in features:
            if feature == "gear":
                values.append(row.get("gear", "") or "missing")
            else:
                values.append(parse_float(row.get(feature, "")))
        matrix.append(values)
    return np.asarray(matrix, dtype=object)


def train_target(cb, args, target, rows, x, feature_names, cat_indices, train_idx, val_idx, test_idx):
    y = np.asarray([parse_float(row.get(target, "")) for row in rows], dtype=np.float32)
    train_pool = cb.Pool(x[train_idx], label=y[train_idx], feature_names=feature_names, cat_features=cat_indices)
    val_pool = cb.Pool(x[val_idx], label=y[val_idx], feature_names=feature_names, cat_features=cat_indices)
    model = cb.CatBoostRegressor(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        random_seed=args.seed,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose_every,
        allow_writing_files=False,
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    metrics = {
        "best_iteration": model.get_best_iteration(),
        "validation": evaluate(cb, model, x, y, feature_names, cat_indices, val_idx),
    }
    if test_idx:
        metrics["test"] = evaluate(cb, model, x, y, feature_names, cat_indices, test_idx)
    return model, metrics


def evaluate(cb, model, x, y, feature_names, cat_indices, indices):
    pool = cb.Pool(x[indices], label=y[indices], feature_names=feature_names, cat_features=cat_indices)
    pred = np.asarray(model.predict(pool), dtype=np.float32)
    true = y[indices].astype(np.float32)
    residual = pred - true
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    return {
        "n": len(indices),
        "r2": math.nan if ss_tot == 0 else 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
    }


def merge_scores(rows: list[dict[str, str]], score_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    score_by_group = {row.get("group_id", ""): row for row in score_rows}
    out = []
    for row in rows:
        score = score_by_group.get(row.get("group_id", ""))
        if score is None:
            continue
        merged = dict(row)
        for col, value in score.items():
            if col != "group_id":
                merged[col] = value
        out.append(merged)
    return out


def filter_rows_to_embedding_bundle(rows: list[dict[str, str]], bundle_path: Path) -> list[dict[str, str]]:
    bundle_ids = set(bundle_metadata_by_group(bundle_path))
    kept = [row for row in rows if row.get("group_id", "") in bundle_ids]
    print(
        f"Filtered rows to embedding bundle coverage: kept={len(kept):,}/{len(rows):,} "
        f"bundle={bundle_path}",
        flush=True,
    )
    return kept


def load_bundle_embeddings_for_rows(bundle_path: Path, rows: list[dict[str, str]]) -> np.ndarray:
    metadata_by_group = bundle_metadata_by_group(bundle_path)
    with zipfile.ZipFile(bundle_path) as z:
        with z.open("embeddings.npy") as f:
            embeddings = np.load(io.BytesIO(f.read()))
    indices = []
    missing = []
    for row in rows:
        group_id = row.get("group_id", "")
        meta = metadata_by_group.get(group_id)
        if meta is None:
            missing.append(group_id)
            continue
        indices.append(int(meta["row_index"]))
    if missing:
        raise SystemExit(f"Embedding bundle is missing {len(missing):,} requested group_id rows.")
    aligned = embeddings[np.asarray(indices, dtype=np.int64)]
    print(f"Loaded aligned Granite embeddings from bundle: {bundle_path} shape={aligned.shape}", flush=True)
    return aligned.astype(np.float32)


def bundle_metadata_by_group(bundle_path: Path) -> dict[str, dict[str, str]]:
    with zipfile.ZipFile(bundle_path) as z:
        with z.open("metadata.csv") as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
    out = {}
    for idx, row in enumerate(rows):
        group_id = row.get("group_id", "")
        if not group_id:
            continue
        row.setdefault("row_index", str(idx))
        out[group_id] = row
    return out


def add_legacy_feature_aliases(rows: list[dict[str, str]]) -> None:
    for row in rows:
        row["lat"] = row.get("lat") or row.get("edna_lat") or row.get("fish_lat", "")
        row["lon"] = row.get("lon") or row.get("edna_lon") or row.get("fish_lon", "")
    add_metadata_features(rows)


def add_metadata_features(rows: list[dict[str, str]]) -> None:
    for row in rows:
        dt = parse_datetime(row.get("eventDateZulu", ""))
        if dt is not None:
            day = dt.timetuple().tm_yday
            row["event_year"] = str(dt.year)
            row["event_dayofyear_sin"] = f"{math.sin(2 * math.pi * day / 366.0):.10g}"
            row["event_dayofyear_cos"] = f"{math.cos(2 * math.pi * day / 366.0):.10g}"
        else:
            row["event_year"] = ""
            row["event_dayofyear_sin"] = ""
            row["event_dayofyear_cos"] = ""
        row["sample_depth_m"] = first_numeric(row.get("minimumDepthInMeters", ""), row.get("maximumDepthInMeters", ""))
        if "log10_distance_to_shore_km" not in row:
            distance = parse_float(row.get("distance_to_shore_km", ""))
            row["log10_distance_to_shore_km"] = f"{math.log10(distance):.10g}" if distance > 0 else ""


def apply_path_replacements(rows: list[dict[str, str]], replacements: list[str]) -> None:
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        parsed.append(tuple(item.split("=", 1)))
    if not parsed:
        return
    for row in rows:
        path = row.get("tile_path", "")
        for old, new in parsed:
            if path.startswith(old):
                row["tile_path"] = new + path[len(old) :]
                break


def add_gear(rows: list[dict[str, str]], raw_metadata_tsv: Path | None) -> None:
    if raw_metadata_tsv is None:
        for row in rows:
            row["gear"] = "missing"
        return
    gear_by_sample: dict[str, str] = {}
    gear_by_material: dict[str, str] = {}
    with raw_metadata_tsv.open(newline="", errors="replace") as f:
        for raw in csv.DictReader(f, delimiter="\t"):
            gear = raw.get("samp_collect_device", "").strip()
            if not gear:
                continue
            if raw.get("samp_name"):
                gear_by_sample[raw["samp_name"]] = gear
            if raw.get("materialSampleID"):
                gear_by_material.setdefault(raw["materialSampleID"], gear)
    for row in rows:
        values = []
        for sample in row.get("sample_names", "").split(";"):
            sample = sample.strip()
            if sample and gear_by_sample.get(sample):
                values.append(gear_by_sample[sample])
        if not values and row.get("materialSampleID"):
            gear = gear_by_material.get(row["materialSampleID"], "")
            if gear:
                values.append(gear)
        unique = sorted(set(values))
        row["gear"] = unique[0] if len(unique) == 1 else ("mixed" if unique else "missing")


def row_indices(rows: list[dict[str, str]]) -> list[int]:
    return [int(row["_row_index"]) for row in rows]


def rows_with_target(rows: list[dict[str, str]], target: str) -> list[dict[str, str]]:
    return [row for row in rows if math.isfinite(parse_float(row.get(target, "")))]


def split_grouped_random(
    rows: list[dict[str, str]],
    group_by: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(split_group_key(row, group_by), []).append(row)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_val = max(1, round(len(keys) * val_fraction))
    n_test = max(1, round(len(keys) * test_fraction))
    val_keys = set(keys[:n_val])
    test_keys = set(keys[n_val : n_val + n_test])
    train_keys = set(keys[n_val + n_test :])
    split_info = {
        "mode": "grouped-random",
        "group_by": group_by,
        "groups": len(keys),
        "train_groups": len(train_keys),
        "val_groups": len(val_keys),
        "test_groups": len(test_keys),
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
    }
    return flatten(groups, train_keys), flatten(groups, val_keys), flatten(groups, test_keys), split_info


def split_group_key(row: dict[str, str], group_by: str) -> str:
    if group_by == "event_date":
        return row.get("eventDateZulu", "")[:10]
    if group_by == "event_date_location":
        return "|".join([row.get("eventDateZulu", "")[:10], row.get("lat", ""), row.get("lon", "")])
    if group_by == "keyfield":
        return row.get("keyfield", "") or row.get("group_id", "")
    raise ValueError(group_by)


def flatten(groups: dict[str, list[dict[str, str]]], keys: set[str]) -> list[dict[str, str]]:
    out = []
    for key in keys:
        out.extend(groups[key])
    return out


def save_feature_importance(model, feature_names: list[str], path: Path) -> None:
    rows = [
        {"feature": feature, "importance": float(value)}
        for feature, value in sorted(zip(feature_names, model.get_feature_importance()), key=lambda item: item[1], reverse=True)
    ]
    write_csv(path, rows, ["feature", "importance"])


def write_predictions(path, cb, model, rows, x, feature_names, cat_indices, target, train_idx, val_idx, test_idx) -> None:
    y = np.asarray([parse_float(row.get(target, "")) for row in rows], dtype=np.float32)
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        if not indices:
            continue
        pool = cb.Pool(x[indices], label=y[indices], feature_names=feature_names, cat_features=cat_indices)
        pred = np.asarray(model.predict(pool), dtype=np.float32)
        for i, idx in enumerate(indices):
            out.append(
                {
                    "split": split,
                    "target": target,
                    "group_id": rows[idx].get("group_id", ""),
                    "keyfield": rows[idx].get("keyfield", ""),
                    "observed": float(y[idx]),
                    "predicted": float(pred[i]),
                    "residual": float(pred[i] - y[idx]),
                }
            )
    write_csv(path, out, ["split", "target", "group_id", "keyfield", "observed", "predicted", "residual"])


def summary_row(args, block, target, train_n, val_n, test_n, metrics, run_dir):
    val = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "assay": args.assay,
        "k": args.k,
        "feature_block": block,
        "target": target,
        "train_rows": train_n,
        "val_rows": val_n,
        "test_rows": test_n,
        "best_iteration": metrics.get("best_iteration", ""),
        "val_r2": val.get("r2", ""),
        "test_r2": test.get("r2", ""),
        "val_rmse": val.get("rmse", ""),
        "test_rmse": test.get("rmse", ""),
        "run_dir": str(run_dir),
    }


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required for this selected NMF CatBoost runner.") from exc


def parse_float(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def first_numeric(*values: str) -> str:
    for value in values:
        parsed = parse_float(value)
        if math.isfinite(parsed):
            return f"{parsed:.10g}"
    return ""


def parse_datetime(value: str):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(value, f, indent=2, default=str)


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for line in lines:
            f.write(f"{line}\n")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_metric(value: Any) -> str:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return ""
    return "nan" if not math.isfinite(parsed) else f"{parsed:.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay", choices=["16s", "18s"], required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--transform", default="hellinger")
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--nmf-scores", type=Path, required=True)
    parser.add_argument("--raw-metadata-tsv", type=Path)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--embeddings-npy", type=Path)
    parser.add_argument("--embeddings-bundle", type=Path, help="Existing Granite embedding bundle ZIP with metadata.csv and embeddings.npy; rows are aligned by group_id.")
    parser.add_argument("--replace-path-prefix", action="append", default=[], help="Rewrite tile paths as OLD=NEW; repeatable for HPC path changes.")
    parser.add_argument("--feature-blocks", nargs="+", choices=FEATURE_BLOCKS, default=list(FEATURE_BLOCKS))
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--split-group-by", choices=["event_date", "event_date_location", "keyfield"], default="event_date")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-train-rows", type=int, default=50)
    parser.add_argument("--min-eval-rows", type=int, default=10)
    parser.add_argument("--model-name", default=granite_models.MODEL_NAME)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    return parser.parse_args()


if __name__ == "__main__":
    main()
