#!/usr/bin/env python3
"""Train plain CatBoost fish abundance-bin classifiers without Granite embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    from train_catboost_granite_two_step import (
        CATBOOST_METADATA_FEATURES,
        CATEGORICAL_METADATA_FEATURES,
        fit_metadata_transform,
        import_catboost,
        resolve_metadata_features,
        transform_metadata,
    )
    from train_granite_fish_classifier import auprc, auroc
    from train_granite_fish_head import MANIFEST_NON_TARGET_COLUMNS, infer_manifest_target_columns, read_manifest_rows
except ModuleNotFoundError:
    from fish.train_catboost_granite_two_step import (
        CATBOOST_METADATA_FEATURES,
        CATEGORICAL_METADATA_FEATURES,
        fit_metadata_transform,
        import_catboost,
        resolve_metadata_features,
        transform_metadata,
    )
    from fish.train_granite_fish_classifier import auprc, auroc
    from fish.train_granite_fish_head import MANIFEST_NON_TARGET_COLUMNS, infer_manifest_target_columns, read_manifest_rows


ID_COLUMNS = {
    "tile_path",
    "tile_date",
    "fish_event_id",
    "fish_time",
    "LAB",
    "REFERENCE",
    "keyfield",
}
SATELLITE_PATTERNS = (
    "_mean_",
    "valid_fraction",
    "window_rows",
    "window_cols",
    "owt_",
    "bgc_",
    "sst",
    "slstr",
    "olci",
    "reflectance",
    "nrrs",
)


def main() -> None:
    args = parse_args()
    apply_feature_mode(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args)
    if not rows:
        raise SystemExit("No input rows found.")
    target_columns = args.target_columns or infer_targets(rows)
    train_idx, val_idx, test_idx = split_indices(len(rows), args.val_fraction, args.test_fraction, args.seed)
    thresholds = compute_hotspot_thresholds(rows, target_columns, train_idx, args.hotspot_quantile)

    metadata_features = resolve_metadata_features(args, rows)
    metadata_transform = fit_metadata_transform(rows, train_idx, metadata_features)
    satellite_features = infer_satellite_features(rows, target_columns, metadata_features, args.feature_mode)
    feature_matrix, feature_names = build_feature_matrix(rows, satellite_features, metadata_transform)
    if feature_matrix.shape[1] == 0:
        raise SystemExit("No features selected. Try --feature-mode metadata, or provide a table with satellite feature columns.")

    print(f"Rows: {len(rows):,}", flush=True)
    print(f"Split sizes: train={len(train_idx):,} validation={len(val_idx):,} test={len(test_idx):,}", flush=True)
    print(f"Targets ({len(target_columns)}): {', '.join(target_columns)}", flush=True)
    print(f"Feature mode: {args.feature_mode}", flush=True)
    print(f"Metadata features: {', '.join(metadata_features) if metadata_features else 'none'}", flush=True)
    print(f"Satellite/tabular features: {len(satellite_features):,}", flush=True)
    print(f"Total feature count: {len(feature_names):,}", flush=True)

    if args.save_artifacts:
        write_hotspot_thresholds(args.out_dir / "hotspot_thresholds.csv", target_columns, thresholds, args.hotspot_quantile)
        write_split_bin_prevalence(args.out_dir / "split_bin_prevalence.csv", rows, target_columns, train_idx, val_idx, test_idx, thresholds)
        write_feature_names(args.out_dir / "feature_names.txt", feature_names)

    cb = import_catboost()
    all_metrics: dict[str, Any] = {}
    summary_rows = []
    for target_idx, target in enumerate(target_columns):
        print(f"\n=== Plain CatBoost fish bin classifier target: {target} ===", flush=True)
        y_bins = target_bins(rows, target, thresholds[target_idx])
        target_dir = args.out_dir / target
        if args.save_artifacts:
            target_dir.mkdir(parents=True, exist_ok=True)
        model = train_target(cb, feature_matrix, feature_names, y_bins, train_idx, val_idx, args, target_dir)
        metrics = {
            "train_bin_counts": bin_counts(y_bins[train_idx]),
            "validation": evaluate_bins(model, cb, feature_matrix, feature_names, y_bins, val_idx),
        }
        if len(test_idx):
            metrics["test"] = evaluate_bins(model, cb, feature_matrix, feature_names, y_bins, test_idx)
        if args.save_artifacts:
            model.save_model(target_dir / f"{target}_bin_classifier.cbm")
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, metrics))
        print(json.dumps(metrics, indent=2), flush=True)

    if args.save_artifacts:
        with (args.out_dir / "metrics.json").open("w") as f:
            json.dump(all_metrics, f, indent=2)
        write_csv(args.out_dir / "summary.csv", summary_rows)
    print_summary(summary_rows)


def read_rows(args):
    if args.input_csv:
        with args.input_csv.open(newline="", errors="replace") as f:
            return list(csv.DictReader(f))
    return read_manifest_rows(args.manifest_csv)


def infer_targets(rows):
    try:
        return infer_manifest_target_columns(rows)
    except Exception:
        sample = rows[0]
        targets = [col for col in sample if col.endswith("_log1p")]
        if targets:
            return targets
        excluded = ID_COLUMNS | set(CATBOOST_METADATA_FEATURES) | MANIFEST_NON_TARGET_COLUMNS
        numeric_cols = [col for col in sample if col not in excluded and not satellite_feature(col) and is_float(sample.get(col, ""))]
        return numeric_cols


def build_feature_matrix(rows, satellite_features, metadata_transform):
    blocks = []
    names = []
    if satellite_features:
        blocks.append(np.array([[parse_float(row.get(feature, "0")) for feature in satellite_features] for row in rows], dtype=np.float32))
        names.extend(satellite_features)
    metadata, metadata_names = transform_metadata(rows, metadata_transform)
    if metadata.size:
        blocks.append(metadata)
        names.extend(metadata_names)
    if not blocks:
        return np.empty((len(rows), 0), dtype=np.float32), []
    return np.concatenate(blocks, axis=1), names


def infer_satellite_features(rows, target_columns, metadata_features, feature_mode):
    if feature_mode == "metadata":
        return []
    sample = rows[0]
    excluded = set(target_columns) | ID_COLUMNS | set(metadata_features)
    excluded.update(CATBOOST_METADATA_FEATURES)
    features = []
    for col in sample:
        if col in excluded:
            continue
        if col in CATEGORICAL_METADATA_FEATURES:
            continue
        if satellite_feature(col) and any(is_float(row.get(col, "")) for row in rows[: min(len(rows), 100)]):
            features.append(col)
    if feature_mode in ("satellite", "all") and not features:
        raise SystemExit("No tabular satellite features found. Use --feature-mode metadata or provide --input-csv with satellite columns.")
    return features


def satellite_feature(col):
    lower = col.lower()
    return any(pattern in lower for pattern in SATELLITE_PATTERNS)


def train_target(cb, x, feature_names, y_bins, train_idx, val_idx, args, target_dir):
    params = {
        "iterations": args.iterations,
        "learning_rate": args.learning_rate,
        "depth": args.depth,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "random_seed": args.seed,
        "od_type": "Iter",
        "od_wait": args.early_stopping_rounds,
        "verbose": args.verbose_every,
        "allow_writing_files": args.save_artifacts,
    }
    if args.save_artifacts:
        params["train_dir"] = str(target_dir / "catboost_info_bin_classifier")
    model = cb.CatBoostClassifier(**params)
    model.fit(
        make_pool(cb, x, y_bins, train_idx, feature_names),
        eval_set=make_pool(cb, x, y_bins, val_idx, feature_names),
        use_best_model=True,
    )
    return model


def evaluate_bins(model, cb, x, feature_names, y_bins, indices):
    if len(indices) == 0:
        return {}
    pool = make_pool(cb, x, y_bins, indices, feature_names)
    probs = model.predict_proba(pool)
    if probs.shape[1] < 3:
        probs = expand_probs(model.classes_, probs)
    y = y_bins[indices].astype(np.int32)
    pred = probs.argmax(axis=1)
    presence_true = (y > 0).astype(np.int32)
    hotspot_true = (y == 2).astype(np.int32)
    presence_prob = 1.0 - probs[:, 0]
    hotspot_prob = probs[:, 2]
    present_mask = presence_true == 1
    hotspot_given = hotspot_prob / np.clip(presence_prob, 1e-8, None)
    return {
        "n": int(len(indices)),
        "zero_n": int((y == 0).sum()),
        "present_n": int((y > 0).sum()),
        "hotspot_n": int((y == 2).sum()),
        "presence_prevalence": float(presence_true.mean()) if len(y) else math.nan,
        "presence_auroc": auroc(presence_true, presence_prob),
        "presence_auprc": auprc(presence_true, presence_prob),
        "hotspot_prevalence": float(hotspot_true.mean()) if len(y) else math.nan,
        "hotspot_auroc_overall": auroc(hotspot_true, hotspot_prob),
        "hotspot_auprc_overall": auprc(hotspot_true, hotspot_prob),
        "hotspot_prevalence_present_only": float(hotspot_true[present_mask].mean()) if present_mask.any() else math.nan,
        "hotspot_auroc_present_only": auroc(hotspot_true[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
        "hotspot_auprc_present_only": auprc(hotspot_true[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
        "bin_accuracy": float((pred == y).mean()) if len(y) else math.nan,
    }


def make_pool(cb, x, y, indices, feature_names):
    return cb.Pool(x[indices], label=y[indices], feature_names=feature_names)


def split_indices(n, val_fraction, test_fraction, seed):
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise SystemExit("--val-fraction and --test-fraction must be non-negative and sum to less than 1.")
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    val_n = max(1, int(n * val_fraction)) if val_fraction > 0 else 0
    test_n = max(1, int(n * test_fraction)) if test_fraction > 0 else 0
    return indices[val_n + test_n :], indices[:val_n], indices[val_n : val_n + test_n]


def target_values(rows, target):
    values = np.array([parse_float(row.get(target, "0")) for row in rows], dtype=np.float32)
    if target.endswith("_log1p"):
        values = np.maximum(0.0, np.expm1(values))
    return values


def target_bins(rows, target, threshold):
    counts = target_values(rows, target)
    bins = np.zeros(len(rows), dtype=np.int32)
    bins[counts > 0] = 1
    bins[counts >= threshold] = 2
    bins[counts <= 0] = 0
    return bins


def compute_hotspot_thresholds(rows, target_columns, train_idx, quantile):
    thresholds = []
    for target in target_columns:
        values = target_values(rows, target)[train_idx]
        positives = values[values > 0]
        thresholds.append(float(np.quantile(positives, quantile)) if len(positives) else 1.0)
    return np.array(thresholds, dtype=np.float32)


def expand_probs(classes, probs):
    expanded = np.zeros((probs.shape[0], 3), dtype=np.float32)
    for col_idx, cls in enumerate(classes):
        expanded[:, int(cls)] = probs[:, col_idx]
    return expanded


def summary_row(target, metrics):
    val = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "target": target,
        "train_zero_n": metrics.get("train_bin_counts", {}).get("zero"),
        "train_present_n": metrics.get("train_bin_counts", {}).get("present"),
        "train_hotspot_n": metrics.get("train_bin_counts", {}).get("hotspot"),
        "val_presence_prevalence": val.get("presence_prevalence"),
        "val_presence_auroc": val.get("presence_auroc"),
        "val_presence_auprc": val.get("presence_auprc"),
        "val_hotspot_prevalence_present_only": val.get("hotspot_prevalence_present_only"),
        "val_hotspot_auprc_present_only": val.get("hotspot_auprc_present_only"),
        "val_bin_accuracy": val.get("bin_accuracy"),
        "test_presence_prevalence": test.get("presence_prevalence"),
        "test_presence_auroc": test.get("presence_auroc"),
        "test_presence_auprc": test.get("presence_auprc"),
        "test_hotspot_prevalence_present_only": test.get("hotspot_prevalence_present_only"),
        "test_hotspot_auprc_present_only": test.get("hotspot_auprc_present_only"),
        "test_bin_accuracy": test.get("bin_accuracy"),
    }


def print_summary(rows):
    columns = [
        "target",
        "val_presence_prevalence",
        "val_presence_auroc",
        "val_presence_auprc",
        "val_hotspot_prevalence_present_only",
        "val_hotspot_auprc_present_only",
        "val_bin_accuracy",
        "test_presence_prevalence",
        "test_presence_auroc",
        "test_presence_auprc",
        "test_hotspot_prevalence_present_only",
        "test_hotspot_auprc_present_only",
        "test_bin_accuracy",
    ]
    print("\n=== Plain CatBoost Fish Bin Summary ===", flush=True)
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def write_hotspot_thresholds(path, target_columns, thresholds, quantile):
    write_csv(path, [{"target": target, "positive_count_quantile": quantile, "hotspot_threshold_count": float(threshold)} for target, threshold in zip(target_columns, thresholds)])


def write_split_bin_prevalence(path, rows, target_columns, train_idx, val_idx, test_idx, thresholds):
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for target_idx, target in enumerate(target_columns):
            bins = target_bins(rows, target, thresholds[target_idx])[indices]
            out.append({"split": split, "target": target, "n": int(len(indices)), "zero_n": int((bins == 0).sum()), "present_n": int((bins > 0).sum()), "hotspot_n": int((bins == 2).sum()), "presence_prevalence": float((bins > 0).mean()) if len(bins) else math.nan, "hotspot_prevalence": float((bins == 2).mean()) if len(bins) else math.nan})
    write_csv(path, out)


def write_feature_names(path, names):
    with path.open("w") as f:
        for name in names:
            f.write(f"{name}\n")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bin_counts(y):
    return {"zero": int((y == 0).sum()), "present": int((y > 0).sum()), "hotspot": int((y == 2).sum())}


def is_float(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def parse_float(value):
    try:
        return float(value or 0.0)
    except ValueError:
        return 0.0


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def apply_feature_mode(args):
    args.include_metadata = args.feature_mode in ("metadata", "all")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest-csv", type=Path)
    source.add_argument("--input-csv", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--feature-mode", choices=["metadata", "satellite", "all"], default="metadata")
    parser.add_argument("--include-metadata", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--metadata-preset", choices=["catboost", "granite", "both"], default="catboost")
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-artifacts", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
