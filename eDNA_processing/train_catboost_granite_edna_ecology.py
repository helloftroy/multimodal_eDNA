#!/usr/bin/env python3
"""Train Stage 1 satellite/metadata-to-ecology regressors.

Inputs are eDNA Granite manifests from make_edna_granite_manifest.py. Features
can be frozen Granite pooled tile embeddings, fish-compatible metadata, or both.
Targets are physiochemical values and eDNA PC axes, trained as one CatBoost
regressor per target so sparse physiochemical columns are allowed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from fish.train_granite_fish_head import (  # noqa: E402
    BACKBONE_EMBED_DIM,
    MODEL_NAME,
    build_granite_backbone,
    call_backbone_encoder,
    compute_metadata_normalization,
    metadata_vector,
    pool_encoder_outputs,
    print_metadata_normalization,
    read_manifest_rows,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parent / "edna_granite_ecology_manifest.csv"
DEFAULT_OUT_DIR = REPO_DIR / "eDNA" / "processed" / "granite_ecology_stage1"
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
NMF_TARGETS = [f"NMF{i}" for i in range(1, 41)]
BASIC_ECOLOGY_METADATA_FEATURES = [
    "fish_lat",
    "fish_lon",
    "fish_dayofyear_sin",
    "fish_dayofyear_cos",
    "fish_lat_sin_f1",
    "fish_lat_cos_f1",
    "fish_lat_sin_f2",
    "fish_lat_cos_f2",
    "fish_lat_sin_f4",
    "fish_lat_cos_f4",
    "fish_lon_sin_f1",
    "fish_lon_cos_f1",
    "fish_lon_sin_f2",
    "fish_lon_cos_f2",
    "fish_lon_sin_f4",
    "fish_lon_cos_f4",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]
BASIS256_METADATA_FEATURES = [
    "match_day_gap",
    "match_distance_km",
    "fish_dayofyear_sin",
    "fish_dayofyear_cos",
    "fish_lat_sin_f1",
    "fish_lat_cos_f1",
    "fish_lat_sin_f2",
    "fish_lat_cos_f2",
    "fish_lat_sin_f4",
    "fish_lat_cos_f4",
    "fish_lon_sin_f1",
    "fish_lon_cos_f1",
    "fish_lon_sin_f2",
    "fish_lon_cos_f2",
    "fish_lon_sin_f4",
    "fish_lon_cos_f4",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]
FULL_BASIS_METADATA_FEATURES = [
    "fish_lat",
    "fish_lon",
    "tile_lat",
    "tile_lon",
    "match_day_gap",
    "match_distance_km",
    "fish_dayofyear_sin",
    "fish_dayofyear_cos",
    "tile_dayofyear_sin",
    "tile_dayofyear_cos",
    "fish_lat_sin_f1",
    "fish_lat_cos_f1",
    "fish_lat_sin_f2",
    "fish_lat_cos_f2",
    "fish_lat_sin_f4",
    "fish_lat_cos_f4",
    "fish_lon_sin_f1",
    "fish_lon_cos_f1",
    "fish_lon_sin_f2",
    "fish_lon_cos_f2",
    "fish_lon_sin_f4",
    "fish_lon_cos_f4",
    "tile_lat_sin_f1",
    "tile_lat_cos_f1",
    "tile_lat_sin_f2",
    "tile_lat_cos_f2",
    "tile_lat_sin_f4",
    "tile_lat_cos_f4",
    "tile_lon_sin_f1",
    "tile_lon_cos_f1",
    "tile_lon_sin_f2",
    "tile_lon_cos_f2",
    "tile_lon_sin_f4",
    "tile_lon_cos_f4",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest_rows(args.manifest_csv)
    rows = resolve_tile_paths(rows, args.replace_path_prefix)
    rows = merge_extra_score_tables(rows, args.extra_scores)
    if args.require_tiles and args.feature_mode in {"satellite", "all"}:
        rows = [row for row in rows if Path(row["tile_path"]).exists()]
    if not rows:
        raise SystemExit("No usable manifest rows.")

    train_idx, val_idx, test_idx = split_indices(len(rows), args.val_fraction, args.test_fraction, args.seed)
    target_columns = resolve_targets(rows, args)
    metadata_features = resolve_metadata_features(args)
    metadata_mean = metadata_std = None
    if metadata_features:
        metadata_mean, metadata_std = compute_metadata_normalization(rows, train_idx, metadata_features)
        print_metadata_normalization(metadata_features, metadata_mean, metadata_std)

    embeddings = load_or_extract_embeddings(args, rows)
    if args.prepare_embeddings_only:
        print("Prepared/saved embeddings; exiting before CatBoost training because --prepare-embeddings-only was set.", flush=True)
        return
    feature_matrix, feature_names = build_feature_matrix(rows, embeddings, args.feature_mode, metadata_features, metadata_mean, metadata_std)
    if feature_matrix.shape[1] == 0:
        raise SystemExit("No features available. Use --feature-mode satellite, metadata, or all.")

    write_feature_names(args.out_dir / "feature_names.txt", feature_names)
    write_json(args.out_dir / "config.json", config_payload(args, target_columns, metadata_features, metadata_mean, metadata_std, feature_names))
    write_split_counts(args.out_dir / "split_target_counts.csv", rows, target_columns, train_idx, val_idx, test_idx)

    print(f"Rows: {len(rows):,}", flush=True)
    print(f"Split sizes: train={len(train_idx):,} validation={len(val_idx):,} test={len(test_idx):,}", flush=True)
    print(f"Feature mode: {args.feature_mode}", flush=True)
    print(f"Feature columns: {len(feature_names):,}", flush=True)
    print(f"Targets ({len(target_columns)}): {', '.join(target_columns)}", flush=True)

    cb = import_catboost()
    all_metrics: dict[str, Any] = {}
    summary_rows = []
    for target in target_columns:
        target_train = indices_with_finite_target(rows, train_idx, target)
        target_val = indices_with_finite_target(rows, val_idx, target)
        target_test = indices_with_finite_target(rows, test_idx, target)
        if len(target_train) < args.min_train_rows or len(target_val) < args.min_eval_rows:
            print(
                f"\n=== Skipping {target}: train={len(target_train):,} validation={len(target_val):,} ===",
                flush=True,
            )
            continue
        print(f"\n=== Training ecology target: {target} ===", flush=True)
        model, metrics = train_target(cb, target, rows, feature_matrix, feature_names, target_train, target_val, target_test, args)
        if args.save_models:
            model_dir = args.out_dir / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(model_dir / f"{target}.cbm")
            save_feature_importance(model, feature_names, args.out_dir / "feature_importance" / f"{target}.csv")
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, len(target_train), len(target_val), len(target_test), metrics))
        print(json.dumps(metrics, indent=2), flush=True)
        if args.save_predictions:
            write_predictions(args.out_dir / "predictions" / f"{target}.csv", model, cb, rows, feature_matrix, feature_names, target, train_idx, val_idx, test_idx)

    write_json(args.out_dir / "metrics.json", all_metrics)
    write_csv(args.out_dir / "summary.csv", summary_rows)
    print_summary(summary_rows)
    print(f"\nSaved Stage 1 ecology run: {args.out_dir}", flush=True)


def load_or_extract_embeddings(args: argparse.Namespace, rows: list[dict[str, str]]) -> np.ndarray:
    if args.feature_mode == "metadata":
        return np.empty((len(rows), 0), dtype=np.float32)
    if args.embeddings_npy and args.embeddings_npy.exists():
        embeddings = np.load(args.embeddings_npy)
        if embeddings.shape[0] != len(rows):
            raise SystemExit(f"Embedding row count {embeddings.shape[0]} does not match manifest rows {len(rows)}.")
        print(f"Loaded embeddings: {args.embeddings_npy} shape={embeddings.shape}", flush=True)
        return embeddings.astype(np.float32)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Extracting Granite pooled embeddings on {device}", flush=True)
    backbone, load_summary = build_granite_backbone(args.model_name, args.local_files_only)
    print(load_summary, flush=True)
    backbone.eval().to(device)

    batches = []
    with torch.no_grad():
        for start in range(0, len(rows), args.embedding_batch_size):
            batch_rows = rows[start : start + args.embedding_batch_size]
            pixel_values = load_tile_batch(batch_rows, args.nan_fill_value).to(device)
            outputs = call_backbone_encoder(backbone, pixel_values)
            pooled = pool_encoder_outputs(outputs).detach().cpu().numpy().astype(np.float32)
            batches.append(pooled)
            print(f"Embedded {min(start + args.embedding_batch_size, len(rows)):,}/{len(rows):,}", flush=True)
    embeddings = np.concatenate(batches, axis=0) if batches else np.empty((len(rows), BACKBONE_EMBED_DIM), dtype=np.float32)
    np.save(args.out_dir / "granite_pooled_embeddings.npy", embeddings)
    if args.save_embeddings_npy:
        args.save_embeddings_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_embeddings_npy, embeddings)
        print(f"Saved embeddings: {args.save_embeddings_npy} shape={embeddings.shape}", flush=True)
    return embeddings


def merge_extra_score_tables(rows: list[dict[str, str]], extra_paths: list[Path] | None) -> list[dict[str, str]]:
    if not extra_paths:
        return rows
    merged = [dict(row) for row in rows]
    row_by_group = {row.get("group_id", ""): row for row in merged if row.get("group_id", "")}
    if not row_by_group:
        raise SystemExit("Cannot merge --extra-scores because manifest rows do not contain group_id.")
    for path in extra_paths:
        extra_rows = read_plain_csv(path)
        if not extra_rows:
            continue
        value_cols = [col for col in extra_rows[0] if col != "group_id"]
        copied = 0
        for extra in extra_rows:
            target = row_by_group.get(extra.get("group_id", ""))
            if target is None:
                continue
            for col in value_cols:
                target[col] = extra.get(col, "")
            copied += 1
        print(f"Merged extra score table: {path} rows_matched={copied:,} columns={', '.join(value_cols)}", flush=True)
    return merged


def read_plain_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def build_feature_matrix(
    rows: list[dict[str, str]],
    embeddings: np.ndarray,
    feature_mode: str,
    metadata_features: list[str],
    metadata_mean: np.ndarray | None,
    metadata_std: np.ndarray | None,
) -> tuple[np.ndarray, list[str]]:
    blocks = []
    names = []
    if feature_mode in {"satellite", "all"}:
        blocks.append(embeddings.astype(np.float32))
        names.extend([f"granite_pooled_{idx:03d}" for idx in range(embeddings.shape[1])])
    if feature_mode in {"metadata", "all"} and metadata_features:
        metadata = np.stack([metadata_vector(row, metadata_features, metadata_mean, metadata_std) for row in rows]).astype(np.float32)
        blocks.append(metadata)
        names.extend([f"metadata_{feature}" for feature in metadata_features])
    if not blocks:
        return np.empty((len(rows), 0), dtype=np.float32), []
    return np.concatenate(blocks, axis=1).astype(np.float32), names


def train_target(cb, target, rows, x, feature_names, train_idx, val_idx, test_idx, args):
    y = np.array([target_value(row, target) for row in rows], dtype=np.float32)
    train_pool = make_pool(cb, x, y, train_idx, feature_names)
    val_pool = make_pool(cb, x, y, val_idx, feature_names)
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
        allow_writing_files=args.allow_catboost_files,
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    metrics = {
        "best_iteration": model.get_best_iteration(),
        "validation": evaluate_regressor(model, cb, x, y, val_idx, feature_names),
    }
    if test_idx:
        metrics["test"] = evaluate_regressor(model, cb, x, y, test_idx, feature_names)
    return model, metrics


def evaluate_regressor(model, cb, x, y, indices, feature_names) -> dict[str, float]:
    pool = make_pool(cb, x, y, indices, feature_names)
    pred = np.asarray(model.predict(pool), dtype=np.float32)
    true = y[indices].astype(np.float32)
    residual = pred - true
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    return {
        "n": int(len(indices)),
        "r2": math.nan if ss_tot == 0.0 else 1.0 - ss_res / ss_tot,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "mean_observed": float(np.mean(true)),
        "mean_predicted": float(np.mean(pred)),
    }


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        arrays.append(np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value))
    return torch.from_numpy(np.stack(arrays, axis=0))


def resolve_targets(rows: list[dict[str, str]], args: argparse.Namespace) -> list[str]:
    if args.target_columns:
        return args.target_columns
    wanted = []
    if args.include_phys_targets:
        wanted.extend(PHYS_TARGETS)
    if args.include_pc_targets:
        wanted.extend(PC_TARGETS)
    if args.include_nmf_targets:
        wanted.extend(NMF_TARGETS)
    return [target for target in wanted if target in rows[0]]


def resolve_metadata_features(args: argparse.Namespace) -> list[str]:
    if args.feature_mode == "satellite":
        return []
    if args.metadata_features:
        return args.metadata_features
    if args.metadata_preset == "ecology":
        return list(BASIC_ECOLOGY_METADATA_FEATURES)
    if args.metadata_preset == "basis256":
        return list(BASIS256_METADATA_FEATURES)
    if args.metadata_preset == "full_basis":
        return list(FULL_BASIS_METADATA_FEATURES)
    raise ValueError(args.metadata_preset)


def split_indices(n: int, val_fraction: float, test_fraction: float, seed: int) -> tuple[list[int], list[int], list[int]]:
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise SystemExit("--val-fraction and --test-fraction must be non-negative and sum to less than 1.")
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    val_n = max(1, int(n * val_fraction)) if val_fraction > 0 else 0
    test_n = max(1, int(n * test_fraction)) if test_fraction > 0 else 0
    val_idx = indices[:val_n]
    test_idx = indices[val_n : val_n + test_n]
    train_idx = indices[val_n + test_n :]
    return train_idx, val_idx, test_idx


def indices_with_finite_target(rows: list[dict[str, str]], indices: list[int], target: str) -> list[int]:
    return [idx for idx in indices if math.isfinite(target_value(rows[idx], target))]


def target_value(row: dict[str, str], target: str) -> float:
    text = row.get(target, "")
    if text is None or str(text).strip() == "":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def make_pool(cb, x: np.ndarray, y: np.ndarray, indices: list[int], feature_names: list[str]):
    return cb.Pool(x[indices], label=y[indices], feature_names=feature_names)


def write_predictions(path, model, cb, rows, x, feature_names, target, train_idx, val_idx, test_idx) -> None:
    out = []
    y = np.array([target_value(row, target) for row in rows], dtype=np.float32)
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        usable = [idx for idx in indices if math.isfinite(float(y[idx]))]
        if not usable:
            continue
        pool = make_pool(cb, x, y, usable, feature_names)
        preds = np.asarray(model.predict(pool), dtype=np.float32)
        for out_i, idx in enumerate(usable):
            row = rows[idx]
            out.append(
                {
                    "split": split,
                    "target": target,
                    "row_index": idx,
                    "edna_event_id": row.get("edna_event_id", ""),
                    "keyfield": row.get("keyfield", ""),
                    "tile_path": row.get("tile_path", ""),
                    "tile_date": row.get("tile_date", ""),
                    "edna_time": row.get("edna_time", ""),
                    "observed": float(y[idx]),
                    "predicted": float(preds[out_i]),
                    "residual": float(preds[out_i] - y[idx]),
                }
            )
    write_csv(path, out)


def write_split_counts(path: Path, rows, target_columns, train_idx, val_idx, test_idx) -> None:
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for target in target_columns:
            usable = indices_with_finite_target(rows, indices, target)
            out.append({"split": split, "target": target, "n": len(usable)})
    write_csv(path, out)


def save_feature_importance(model, feature_names: list[str], path: Path) -> None:
    importances = model.get_feature_importance()
    rows = sorted(
        ({"feature": feature, "importance": float(importance)} for feature, importance in zip(feature_names, importances)),
        key=lambda row: row["importance"],
        reverse=True,
    )
    write_csv(path, rows)


def summary_row(target: str, train_n: int, val_n: int, test_n: int, metrics: dict[str, Any]) -> dict[str, Any]:
    val = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "target": target,
        "train_rows": train_n,
        "val_rows": val_n,
        "test_rows": test_n,
        "best_iteration": metrics.get("best_iteration"),
        "val_r2": val.get("r2"),
        "val_rmse": val.get("rmse"),
        "val_mae": val.get("mae"),
        "test_r2": test.get("r2"),
        "test_rmse": test.get("rmse"),
        "test_mae": test.get("mae"),
    }


def print_summary(rows: list[dict[str, Any]]) -> None:
    columns = ["target", "train_rows", "val_rows", "test_rows", "val_r2", "val_rmse", "test_r2", "test_rmse"]
    print("\n=== Stage 1 Ecology Summary ===", flush=True)
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def config_payload(args, target_columns, metadata_features, metadata_mean, metadata_std, feature_names):
    return {
        "args": stringify_paths(vars(args)),
        "target_columns": target_columns,
        "metadata_features": metadata_features,
        "metadata_standardization": "train_mean_std" if metadata_features else "none",
        "metadata_mean": metadata_mean.tolist() if metadata_mean is not None else [],
        "metadata_std": metadata_std.tolist() if metadata_std is not None else [],
        "feature_count": len(feature_names),
    }


def stringify_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: stringify_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [stringify_paths(item) for item in value]
    return value


def resolve_tile_paths(rows: list[dict[str, str]], replacements: list[str]) -> list[dict[str, str]]:
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        parsed.append(tuple(item.split("=", 1)))
    out = []
    for row in rows:
        row = dict(row)
        path = row.get("tile_path", "")
        for old, new in parsed:
            if path.startswith(old):
                path = new + path[len(old) :]
                break
        row["tile_path"] = path
        out.append(row)
    return out


def write_feature_names(path: Path, feature_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for name in feature_names:
            f.write(f"{name}\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required for this Stage 1 trainer.") from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if not math.isfinite(value) else f"{value:.4f}"
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--extra-scores", type=Path, action="append", help="Optional score table(s), joined to manifest rows by group_id before target resolution.")
    parser.add_argument("--include-phys-targets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-pc-targets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-nmf-targets", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--feature-mode", choices=["satellite", "metadata", "all"], default="all")
    parser.add_argument("--metadata-preset", choices=["ecology", "basis256", "full_basis"], default="basis256")
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--embeddings-npy", type=Path)
    parser.add_argument("--save-embeddings-npy", type=Path, help="Save extracted Granite embeddings to this .npy path for reuse.")
    parser.add_argument("--prepare-embeddings-only", action="store_true", help="Extract/save embeddings and exit before fitting CatBoost models.")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[])
    parser.add_argument("--require-tiles", action="store_true")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--min-train-rows", type=int, default=50)
    parser.add_argument("--min-eval-rows", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--allow-catboost-files", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
