#!/usr/bin/env python3
"""Train two-step CatBoost heads on frozen Granite pooled tile embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from train_granite_fish_classifier import auprc, auroc
    from train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        infer_manifest_target_columns,
        pool_encoder_outputs,
        read_manifest_rows,
    )
except ModuleNotFoundError:
    from fish.train_granite_fish_classifier import auprc, auroc
    from fish.train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        infer_manifest_target_columns,
        pool_encoder_outputs,
        read_manifest_rows,
    )


CATBOOST_METADATA_FEATURES = [
    "source_dataset",
    "fish_year",
    "fish_month",
    "fish_dayofyear_sin",
    "fish_dayofyear_cos",
    "fish_lat",
    "fish_lon",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "gear",
    "region",
    "sub_region",
]
GRANITE_METADATA_FEATURES = [
    "source_dataset",
    "fish_lat",
    "fish_lon",
    "tile_lat",
    "tile_lon",
    "match_day_gap",
    "match_distance_km",
    "fish_month_sin",
    "fish_month_cos",
    "tile_month_sin",
    "tile_month_cos",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "gear",
    "region",
    "sub_region",
]
CATEGORICAL_METADATA_FEATURES = {"gear", "source_dataset", "region", "sub_region"}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest_rows(args.manifest_csv)
    rows = resolve_tile_paths(rows, args.replace_path_prefix)
    if args.require_tiles:
        rows = [row for row in rows if Path(row["tile_path"]).exists()]
    if not rows:
        raise SystemExit("No manifest rows with usable tile paths.")

    target_columns = args.target_columns or infer_manifest_target_columns(rows)
    train_idx, val_idx, test_idx = split_indices(len(rows), args.val_fraction, args.test_fraction, args.seed)
    print(f"Rows: {len(rows):,}", flush=True)
    print(f"Split sizes: train={len(train_idx):,} validation={len(val_idx):,} test={len(test_idx):,}", flush=True)
    print(f"Targets ({len(target_columns)}): {', '.join(target_columns)}", flush=True)

    metadata_features = resolve_metadata_features(args, rows)
    metadata_transform = fit_metadata_transform(rows, train_idx, metadata_features)
    if metadata_transform["numeric_features"]:
        print_metadata_normalization(
            metadata_transform["numeric_features"],
            metadata_transform["numeric_mean"],
            metadata_transform["numeric_std"],
        )
    if metadata_transform["categorical_features"]:
        for feature in metadata_transform["categorical_features"]:
            print(
                f"Metadata one-hot: {feature} categories={', '.join(metadata_transform['categorical_categories'][feature])}",
                flush=True,
            )

    embeddings = load_or_extract_embeddings(args, rows)
    feature_matrix, feature_names = build_feature_matrix(rows, embeddings, metadata_transform)
    np.save(args.out_dir / "feature_matrix.npy", feature_matrix.astype(np.float32))
    write_feature_names(args.out_dir / "feature_names.txt", feature_names)
    write_split_prevalence(args.out_dir / "split_prevalence.csv", rows, target_columns, train_idx, val_idx, test_idx)

    cb = import_catboost()
    all_metrics: dict[str, Any] = {}
    summary_rows = []
    for target in target_columns:
        print(f"\n=== CatBoost Granite two-step target: {target} ===", flush=True)
        target_dir = args.out_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)
        metrics = train_target(
            cb,
            target,
            rows,
            feature_matrix,
            feature_names,
            train_idx,
            val_idx,
            test_idx,
            args,
            target_dir,
        )
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, len(train_idx), len(val_idx), len(test_idx), metrics))
        print(json.dumps(metrics, indent=2), flush=True)

    with (args.out_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)
    write_csv(args.out_dir / "summary.csv", summary_rows)
    print_summary(summary_rows)
    write_config(args.out_dir / "config.json", args, target_columns, metadata_features, metadata_transform, feature_names)
    print(f"\nSaved CatBoost Granite two-step run: {args.out_dir}", flush=True)


def load_or_extract_embeddings(args: argparse.Namespace, rows: list[dict[str, str]]) -> np.ndarray:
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
    embeddings = np.concatenate(batches, axis=0)
    np.save(args.out_dir / "granite_pooled_embeddings.npy", embeddings)
    return embeddings


def train_target(
    cb,
    target: str,
    rows: list[dict[str, str]],
    feature_matrix: np.ndarray,
    feature_names: list[str],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    args: argparse.Namespace,
    target_dir: Path,
) -> dict[str, Any]:
    y_log = np.array([math.log1p(max(0.0, parse_float(row.get(target, "0")))) for row in rows], dtype=np.float32)
    y_present = (y_log > 0.0).astype(np.float32)
    positive_train_idx = [idx for idx in train_idx if y_present[idx] > 0.5]
    if not positive_train_idx:
        raise SystemExit(f"No positive training rows for {target}.")

    classifier = cb.CatBoostClassifier(
        iterations=args.classifier_iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=args.seed,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose_every,
        train_dir=str(target_dir / "catboost_info_classifier"),
        allow_writing_files=True,
    )
    clf_train = make_pool(cb, feature_matrix, y_present, train_idx, feature_names)
    clf_val = make_pool(cb, feature_matrix, y_present, val_idx, feature_names)
    classifier.fit(clf_train, eval_set=clf_val, use_best_model=True)

    positive_val_idx = [idx for idx in val_idx if y_present[idx] > 0.5]
    regressor = fit_positive_regressor(cb, feature_matrix, y_log, positive_train_idx, positive_val_idx, feature_names, args, target_dir)

    classifier.save_model(target_dir / f"{target}_presence_classifier.cbm")
    save_regressor(regressor, target_dir / f"{target}_positive_log_regressor.cbm")
    save_feature_importance(classifier, feature_names, target_dir / "classifier_feature_importance.csv")
    save_feature_importance(regressor, feature_names, target_dir / "positive_regressor_feature_importance.csv")

    metrics = {
        "classifier_best_iteration": classifier.get_best_iteration(),
        "regressor_best_iteration": regressor.get_best_iteration(),
        "train_positive_rows": len(positive_train_idx),
        "val_positive_rows": len(positive_val_idx),
        "validation": evaluate_two_step(cb, classifier, regressor, feature_matrix, y_present, y_log, val_idx, feature_names),
    }
    if test_idx:
        metrics["test"] = evaluate_two_step(cb, classifier, regressor, feature_matrix, y_present, y_log, test_idx, feature_names)

    pred_rows = []
    for split_name, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        pred_rows.extend(make_prediction_rows(cb, classifier, regressor, rows, feature_matrix, y_present, y_log, indices, feature_names, target, split_name))
    write_csv(target_dir / "predictions.csv", pred_rows)
    return metrics


def fit_positive_regressor(cb, feature_matrix, y_log, positive_train_idx, positive_val_idx, feature_names, args, target_dir):
    if len(positive_train_idx) < 2:
        return ConstantRegressor(float(np.mean(y_log[positive_train_idx])), reason="fewer_than_two_positive_training_rows")
    regressor = cb.CatBoostRegressor(
        iterations=args.regressor_iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=args.seed,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose_every,
        train_dir=str(target_dir / "catboost_info_positive_regressor"),
        allow_writing_files=True,
    )
    reg_train = make_pool(cb, feature_matrix, y_log, positive_train_idx, feature_names)
    reg_val_idx = positive_val_idx or positive_train_idx
    reg_val = make_pool(cb, feature_matrix, y_log, reg_val_idx, feature_names)
    try:
        regressor.fit(reg_train, eval_set=reg_val, use_best_model=True)
        return regressor
    except Exception as exc:
        message = str(exc)
        if "All features are either constant or ignored" not in message:
            raise
        print(f"Positive regressor fallback: {message}", flush=True)
        return ConstantRegressor(float(np.mean(y_log[positive_train_idx])), reason="catboost_constant_features")


class ConstantRegressor:
    def __init__(self, value: float, reason: str) -> None:
        self.value = float(value)
        self.reason = reason

    def predict(self, pool):
        return np.full(pool.num_row(), self.value, dtype=np.float32)

    def get_best_iteration(self):
        return -1

    def get_feature_importance(self):
        return None

    def save_model(self, path: Path) -> None:
        with Path(path).with_suffix(".json").open("w") as f:
            json.dump({"type": "constant_regressor", "value": self.value, "reason": self.reason}, f, indent=2)


def save_regressor(regressor, path: Path) -> None:
    regressor.save_model(path)


def evaluate_two_step(cb, classifier, regressor, x, y_present, y_log, indices, feature_names) -> dict[str, Any]:
    if not indices:
        return {}
    pool = make_pool(cb, x, y_present, indices, feature_names)
    probs = classifier.predict_proba(pool)[:, 1]
    positive_log_pred = regressor.predict(pool)
    expected_count = probs * np.maximum(0.0, np.expm1(positive_log_pred))
    combined_log = np.log1p(expected_count)
    positive_idx = [idx for idx in indices if y_present[idx] > 0.5]
    positive_metrics = {}
    if positive_idx:
        pos_pool = make_pool(cb, x, y_log, positive_idx, feature_names)
        positive_metrics = regression_metrics(y_log[positive_idx], regressor.predict(pos_pool))
    return {
        "classifier": binary_metrics(y_present[indices], probs),
        "positive_regressor": positive_metrics,
        "combined_log_count": regression_metrics(y_log[indices], combined_log),
        "expected_raw_count": regression_metrics(np.expm1(y_log[indices]), expected_count),
    }


def make_prediction_rows(cb, classifier, regressor, rows, x, y_present, y_log, indices, feature_names, target, split_name):
    if not indices:
        return []
    pool = make_pool(cb, x, y_present, indices, feature_names)
    probs = classifier.predict_proba(pool)[:, 1]
    positive_log_pred = regressor.predict(pool)
    expected_count = probs * np.maximum(0.0, np.expm1(positive_log_pred))
    combined_log = np.log1p(expected_count)
    out = []
    for out_i, idx in enumerate(indices):
        actual_log = float(y_log[idx])
        pred_log = float(combined_log[out_i])
        row = rows[idx]
        out.append(
            {
                "split": split_name,
                "target": target,
                "row_index": idx,
                "fish_event_id": row.get("fish_event_id", ""),
                "tile_path": row.get("tile_path", ""),
                "tile_date": row.get("tile_date", ""),
                "fish_time": row.get("fish_time", ""),
                "observed_presence": int(y_present[idx]),
                "predicted_probability": float(probs[out_i]),
                "observed_log_abundance": actual_log,
                "predicted_log_abundance_positive_head": float(positive_log_pred[out_i]),
                "combined_log1p_prediction": pred_log,
                "observed_raw_count": float(math.expm1(actual_log)),
                "expected_raw_abundance_probability_times_positive_head": float(expected_count[out_i]),
                "residual_log": pred_log - actual_log,
            }
        )
    return out


def build_feature_matrix(
    rows: list[dict[str, str]],
    embeddings: np.ndarray,
    metadata_transform: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    feature_blocks = [embeddings.astype(np.float32)]
    feature_names = [f"granite_pooled_{idx:03d}" for idx in range(embeddings.shape[1])]
    metadata, metadata_names = transform_metadata(rows, metadata_transform)
    if metadata.size:
        feature_blocks.append(metadata)
        feature_names.extend(metadata_names)
    return np.concatenate(feature_blocks, axis=1), feature_names


def resolve_metadata_features(args: argparse.Namespace, rows: list[dict[str, str]]) -> list[str]:
    if not args.include_metadata:
        return []
    features = args.metadata_features or metadata_preset_features(args.metadata_preset)
    raw_columns = set(rows[0])
    resolved = []
    missing = []
    for feature in features:
        if feature in raw_columns or is_derived_metadata_feature(feature):
            resolved.append(feature)
        elif feature in CATEGORICAL_METADATA_FEATURES:
            # Gear is not available for GF/CRCP manifests; skip it like tree_model does.
            continue
        else:
            missing.append(feature)
    if missing:
        print(f"Metadata features missing from manifest and filled as 0: {', '.join(missing)}", flush=True)
        resolved.extend(missing)
    print(f"Metadata preset: {args.metadata_preset}; features: {', '.join(resolved)}", flush=True)
    return resolved


def metadata_preset_features(preset: str) -> list[str]:
    if preset == "none":
        return []
    if preset == "catboost":
        return list(CATBOOST_METADATA_FEATURES)
    if preset == "granite":
        return list(GRANITE_METADATA_FEATURES)
    if preset == "both":
        return list(dict.fromkeys(CATBOOST_METADATA_FEATURES + GRANITE_METADATA_FEATURES))
    raise ValueError(preset)


def fit_metadata_transform(rows: list[dict[str, str]], train_idx: list[int], metadata_features: list[str]) -> dict[str, Any]:
    numeric_features = [feature for feature in metadata_features if feature not in CATEGORICAL_METADATA_FEATURES]
    categorical_features = [feature for feature in metadata_features if feature in CATEGORICAL_METADATA_FEATURES]
    numeric_mean = np.zeros(len(numeric_features), dtype=np.float32)
    numeric_std = np.ones(len(numeric_features), dtype=np.float32)
    if numeric_features:
        matrix = np.stack([metadata_numeric_vector(rows[int(idx)], numeric_features) for idx in train_idx]).astype(np.float32)
        numeric_mean = matrix.mean(axis=0).astype(np.float32)
        numeric_std = matrix.std(axis=0).astype(np.float32)
        numeric_std = np.where(numeric_std < 1e-6, 1.0, numeric_std).astype(np.float32)
    categorical_categories = {}
    for feature in categorical_features:
        values = sorted({metadata_categorical_value(rows[int(idx)], feature) for idx in train_idx})
        categorical_categories[feature] = values or ["NA"]
    return {
        "numeric_features": numeric_features,
        "numeric_mean": numeric_mean,
        "numeric_std": numeric_std,
        "categorical_features": categorical_features,
        "categorical_categories": categorical_categories,
    }


def transform_metadata(rows: list[dict[str, str]], transform: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    blocks = []
    names = []
    numeric_features = transform["numeric_features"]
    if numeric_features:
        matrix = np.stack([metadata_numeric_vector(row, numeric_features) for row in rows]).astype(np.float32)
        matrix = (matrix - transform["numeric_mean"]) / transform["numeric_std"]
        blocks.append(matrix)
        names.extend([f"metadata_{feature}" for feature in numeric_features])
    for feature in transform["categorical_features"]:
        categories = transform["categorical_categories"][feature]
        category_to_idx = {value: idx for idx, value in enumerate(categories)}
        one_hot = np.zeros((len(rows), len(categories)), dtype=np.float32)
        for row_idx, row in enumerate(rows):
            value = metadata_categorical_value(row, feature)
            if value in category_to_idx:
                one_hot[row_idx, category_to_idx[value]] = 1.0
        blocks.append(one_hot)
        names.extend([f"metadata_{feature}={category}" for category in categories])
    if not blocks:
        return np.empty((len(rows), 0), dtype=np.float32), []
    return np.concatenate(blocks, axis=1), names


def metadata_numeric_vector(row: dict[str, str], features: list[str]) -> np.ndarray:
    return np.array([metadata_numeric_value(row, feature) for feature in features], dtype=np.float32)


def metadata_numeric_value(row: dict[str, str], feature: str) -> float:
    if feature == "fish_year":
        return date_component(row.get("fish_time", ""), "year", row.get("fish_year", ""))
    if feature == "fish_month":
        return date_component(row.get("fish_time", ""), "month", row.get("fish_month", ""))
    if feature == "fish_dayofyear_sin":
        return dayofyear_circular_feature(row.get("fish_time", ""), "sin", row.get("fish_dayofyear", ""))
    if feature == "fish_dayofyear_cos":
        return dayofyear_circular_feature(row.get("fish_time", ""), "cos", row.get("fish_dayofyear", ""))
    if feature == "fish_month_sin":
        return month_circular_feature(row.get("fish_time", ""), "sin")
    if feature == "fish_month_cos":
        return month_circular_feature(row.get("fish_time", ""), "cos")
    if feature == "tile_month_sin":
        return month_circular_feature(row.get("tile_date", ""), "sin")
    if feature == "tile_month_cos":
        return month_circular_feature(row.get("tile_date", ""), "cos")
    return parse_float(row.get(feature, "0"))


def metadata_categorical_value(row: dict[str, str], feature: str) -> str:
    return row.get(feature, "") or "NA"


def is_derived_metadata_feature(feature: str) -> bool:
    return feature in {
        "fish_year",
        "fish_month",
        "fish_dayofyear_sin",
        "fish_dayofyear_cos",
        "fish_month_sin",
        "fish_month_cos",
        "tile_month_sin",
        "tile_month_cos",
    }


def date_component(text: str, component: str, fallback: str = "") -> float:
    if text:
        try:
            dt = datetime_from_text(text)
            return float(dt.year if component == "year" else dt.month)
        except ValueError:
            pass
    return parse_float(fallback)


def month_circular_feature(text: str, component: str) -> float:
    try:
        month = datetime_from_text(text).month
    except ValueError:
        return 0.0
    angle = 2.0 * math.pi * (month - 1) / 12.0
    return math.sin(angle) if component == "sin" else math.cos(angle)


def dayofyear_circular_feature(text: str, component: str, fallback: str = "") -> float:
    try:
        day = datetime_from_text(text).timetuple().tm_yday
    except ValueError:
        try:
            day = int(float(fallback))
        except ValueError:
            return 0.0
    angle = 2.0 * math.pi * (day - 1) / 365.25
    return math.sin(angle) if component == "sin" else math.cos(angle)


def datetime_from_text(text: str):
    from datetime import datetime

    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def print_metadata_normalization(metadata_features: list[str], mean: np.ndarray, std: np.ndarray) -> None:
    print("Metadata standardization: using train split mean/std.", flush=True)
    for feature, mu, sigma in zip(metadata_features, mean, std):
        print(f"Metadata standardization: {feature} mean={mu:.6g} std={sigma:.6g}", flush=True)


def split_indices(n: int, val_fraction: float, test_fraction: float, seed: int) -> tuple[list[int], list[int], list[int]]:
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise SystemExit("--val-fraction and --test-fraction must be non-negative and sum to less than 1.")
    val_n = max(1, int(n * val_fraction)) if val_fraction > 0 else 0
    test_n = max(1, int(n * test_fraction)) if test_fraction > 0 else 0
    train_n = n - val_n - test_n
    splits = torch.utils.data.random_split(range(n), [train_n, val_n, test_n], generator=torch.Generator().manual_seed(seed))
    return [int(i) for i in splits[0].indices], [int(i) for i in splits[1].indices], [int(i) for i in splits[2].indices]


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        arrays.append(np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value))
    return torch.from_numpy(np.stack(arrays, axis=0))


def make_pool(cb, x: np.ndarray, y: np.ndarray, indices: list[int], feature_names: list[str]):
    return cb.Pool(x[indices], label=y[indices], feature_names=feature_names)


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": auroc(y_true.astype(np.int32), y_score),
        "average_precision": auprc(y_true.astype(np.int32), y_score),
        "prevalence": float(np.mean(y_true)) if len(y_true) else math.nan,
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = np.asarray(y_pred) - np.asarray(y_true)
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))) if len(residual) else math.nan,
        "mae": float(np.mean(np.abs(residual))) if len(residual) else math.nan,
        "r2": math.nan if ss_tot == 0.0 else 1.0 - ss_res / ss_tot,
        "mean_observed": float(np.mean(y_true)) if len(y_true) else math.nan,
        "mean_predicted": float(np.mean(y_pred)) if len(y_pred) else math.nan,
    }


def summary_row(target: str, train_n: int, val_n: int, test_n: int, metrics: dict[str, Any]) -> dict[str, Any]:
    val_classifier = metrics.get("validation", {}).get("classifier", {})
    test_classifier = metrics.get("test", {}).get("classifier", {})
    val_combined = metrics.get("validation", {}).get("combined_log_count", {})
    test_combined = metrics.get("test", {}).get("combined_log_count", {})
    val_positive = metrics.get("validation", {}).get("positive_regressor", {})
    test_positive = metrics.get("test", {}).get("positive_regressor", {})
    val_raw = metrics.get("validation", {}).get("expected_raw_count", {})
    test_raw = metrics.get("test", {}).get("expected_raw_count", {})
    return {
        "target": target,
        "train_rows": train_n,
        "val_rows": val_n,
        "test_rows": test_n,
        "train_positive_rows": metrics.get("train_positive_rows"),
        "val_positive_rows": metrics.get("val_positive_rows"),
        "val_auroc": val_classifier.get("roc_auc"),
        "test_auroc": test_classifier.get("roc_auc"),
        "val_auprc": val_classifier.get("average_precision"),
        "test_auprc": test_classifier.get("average_precision"),
        "val_combined_log_r2": val_combined.get("r2"),
        "test_combined_log_r2": test_combined.get("r2"),
        "val_positive_log_r2": val_positive.get("r2"),
        "test_positive_log_r2": test_positive.get("r2"),
        "val_expected_raw_rmse": val_raw.get("rmse"),
        "test_expected_raw_rmse": test_raw.get("rmse"),
        "val_expected_raw_mae": val_raw.get("mae"),
        "test_expected_raw_mae": test_raw.get("mae"),
    }


def print_summary(rows: list[dict[str, Any]]) -> None:
    columns = ["target", "test_auroc", "test_auprc", "test_combined_log_r2", "test_positive_log_r2", "test_expected_raw_rmse", "test_expected_raw_mae"]
    print("\n=== CatBoost Granite Two-Step Summary ===", flush=True)
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def write_split_prevalence(path: Path, rows: list[dict[str, str]], target_columns: list[str], train_idx: list[int], val_idx: list[int], test_idx: list[int]) -> None:
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for target in target_columns:
            values = [parse_float(rows[idx].get(target, "0")) for idx in indices]
            positive_n = sum(1 for value in values if value > 0)
            out.append({"split": split, "target": target, "n": len(indices), "positive_n": positive_n, "prevalence": positive_n / len(indices)})
    write_csv(path, out)


def save_feature_importance(model, feature_names: list[str], path: Path) -> None:
    importances = model.get_feature_importance()
    if importances is None:
        rows = [{"feature": feature, "importance": 0.0} for feature in feature_names]
        write_csv(path, rows)
        return
    rows = sorted(
        ({"feature": feature, "importance": float(importance)} for feature, importance in zip(feature_names, importances)),
        key=lambda row: row["importance"],
        reverse=True,
    )
    write_csv(path, rows)


def write_feature_names(path: Path, feature_names: list[str]) -> None:
    with path.open("w") as f:
        for name in feature_names:
            f.write(f"{name}\n")


def write_config(path: Path, args: argparse.Namespace, target_columns: list[str], metadata_features: list[str], metadata_transform: dict[str, Any], feature_names: list[str]) -> None:
    payload = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "target_columns": target_columns,
        "metadata_preset": args.metadata_preset,
        "metadata_features": metadata_features,
        "metadata_standardization": "train_mean_std" if metadata_features else "none",
        "metadata_numeric_features": metadata_transform["numeric_features"],
        "metadata_numeric_mean": metadata_transform["numeric_mean"].tolist(),
        "metadata_numeric_std": metadata_transform["numeric_std"].tolist(),
        "metadata_categorical_features": metadata_transform["categorical_features"],
        "metadata_categorical_categories": metadata_transform["categorical_categories"],
        "feature_count": len(feature_names),
    }
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def resolve_tile_paths(rows: list[dict[str, str]], replacements: list[str]) -> list[dict[str, str]]:
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        parsed.append(tuple(item.split("=", 1)))
    out = []
    for row in rows:
        row = dict(row)
        path = row["tile_path"]
        for old, new in parsed:
            if path.startswith(old):
                path = new + path[len(old) :]
                break
        row["tile_path"] = path
        out.append(row)
    return out


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required. Install with conda or pip in the Granite environment.") from exc


def parse_float(value: str | None) -> float:
    try:
        return float(value or 0.0)
    except ValueError:
        return 0.0


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if not math.isfinite(value) else f"{value:.4f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=Path("gf_maxn_top10_granite_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("model_runs/catboost_granite_two_step"))
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--include-metadata", action="store_true")
    parser.add_argument("--metadata-preset", choices=["catboost", "granite", "both"], default="catboost", help="Default metadata feature set when --metadata-features is omitted.")
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--embeddings-npy", type=Path, help="Optional precomputed pooled embedding matrix matching manifest row order.")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--classifier-iterations", type=int, default=500)
    parser.add_argument("--regressor-iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[])
    parser.add_argument("--require-tiles", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
