#!/usr/bin/env python3
"""Train CatBoost baselines from the tree-model feature table.

This script trains one model per target. By default it predicts log1p(count)
targets for the top ten FWC FIM species/taxa and prints training progress to the
terminal.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODEL_DIR / "data"
INPUT_CSV = DATA_DIR / "tree_training_table.csv"
RUNS_DIR = MODEL_DIR / "runs"

RAW_COUNT_TARGETS = [
    "eucinostomus",
    "pinfish",
    "blue_crab",
    "tidewater_mojarra",
    "bay_anchovy",
    "silver_jenny",
    "silversides",
    "clown_goby",
    "pink_shrimp",
    "silver_perch",
]
PRESENCE_TARGETS = [f"{target}_present" for target in RAW_COUNT_TARGETS]
LOG_COUNT_TARGETS = [f"{target}_log1p" for target in RAW_COUNT_TARGETS]
ALL_TARGETS = PRESENCE_TARGETS + LOG_COUNT_TARGETS + RAW_COUNT_TARGETS

CAT_FEATURES = ["gear", "product_before_fish"]
DROP_COLUMNS = {
    "fish_event_id",
    "fish_time",
    "product_name",
    "product_start_utc",
    *ALL_TARGETS,
}


def main() -> None:
    args = parse_args()
    cb = import_catboost()
    rows = read_rows(args.input_csv)
    if not rows:
        raise SystemExit(f"No rows found in {args.input_csv}")

    add_derived_columns(rows)
    rows = filter_rows(rows, args.valid_column, args.min_valid_fraction)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    if not rows:
        raise SystemExit("No rows left after filtering.")

    target_cols = target_columns(args.target_mode, rows[0])
    if not target_cols:
        raise SystemExit(f"No {args.target_mode} target columns found in {args.input_csv}")
    all_target_cols = all_target_columns(rows[0])
    feature_cols = infer_feature_columns(
        rows,
        target_cols,
        all_target_cols,
        args.feature_mode,
        args.grid_size,
        args.include_time_features,
        args.include_location_features,
        args.include_product_features,
        args.include_quality_features,
        args.include_gear,
    )
    cat_features = [col for col in CAT_FEATURES if col in feature_cols]

    train_rows, val_rows, test_rows = split_by_year(rows, args.val_year, args.test_year)
    run_dir = make_run_dir(args.out_dir)
    save_feature_list(run_dir / "feature_columns.txt", feature_cols, cat_features)

    print(f"Rows after filtering: {len(rows):,}")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Grid size: {args.grid_size}")
    print(f"Valid filter: {args.valid_column} >= {args.min_valid_fraction:g}")
    print(f"Include time features: {args.include_time_features}")
    print(f"Include location features: {args.include_location_features}")
    print(f"Include product features: {args.include_product_features}")
    print(f"Include quality features: {args.include_quality_features}")
    print(f"Include gear: {args.include_gear}")
    print(f"Train/val/test rows: {len(train_rows):,}/{len(val_rows):,}/{len(test_rows):,}")
    print(f"Feature columns: {len(feature_cols):,}")
    print(f"Categorical features: {cat_features}")
    print(f"Targets: {target_cols}")
    print(f"Run dir: {run_dir}")

    all_metrics = {}
    summary_rows = []
    shap_rows = []
    for target in target_cols:
        print(f"\n=== Training target: {target} ===")
        model, metrics, target_shap_rows = train_one_target(
            cb,
            target,
            train_rows,
            val_rows,
            test_rows,
            feature_cols,
            cat_features,
            args,
            run_dir,
        )
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, len(train_rows), len(val_rows), len(test_rows), metrics))
        shap_rows.extend(target_shap_rows)
        model.save_model(run_dir / f"{target}.cbm")

    with (run_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)
    if summary_rows:
        print_summary_table(summary_rows, args.target_mode)
        save_summary_table(summary_rows, run_dir / "summary.csv")
    if shap_rows:
        print_shap_table(shap_rows)
        save_shap_table(shap_rows, run_dir / "shap_summary.csv")
    print(f"\nSaved metrics: {run_dir / 'metrics.json'}")


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit(
            "catboost is not installed. Try:\n"
            "  python -m pip install catboost scikit-learn\n"
            "or with conda/mamba:\n"
            "  conda install -c conda-forge catboost scikit-learn"
        ) from exc


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def add_derived_columns(rows: list[dict[str, str]]) -> None:
    for row in rows:
        if row.get("fish_time"):
            fish_time = parse_utc(row["fish_time"])
            row.setdefault("fish_year", str(fish_time.year))
            row.setdefault("fish_month", str(fish_time.month))
            row.setdefault("fish_dayofyear", str(fish_time.timetuple().tm_yday))


def filter_rows(rows: list[dict[str, str]], valid_column: str, min_valid_fraction: float) -> list[dict[str, str]]:
    kept = []
    for row in rows:
        try:
            valid_fraction = float(row.get(valid_column, "0") or 0)
        except ValueError:
            valid_fraction = 0.0
        if valid_fraction < min_valid_fraction:
            continue
        kept.append(row)
    return kept


def target_columns(mode: str, sample: dict[str, str]) -> list[str]:
    sample_cols = set(sample)
    if mode == "presence":
        fixed = [target for target in PRESENCE_TARGETS if target in sample_cols]
        return fixed or sorted(col for col in sample if col.endswith("_present"))
    if mode == "log_count":
        fixed = [target for target in LOG_COUNT_TARGETS if target in sample_cols]
        return fixed or sorted(col for col in sample if col.endswith("_log1p"))
    if mode == "raw_count":
        fixed = [target for target in RAW_COUNT_TARGETS if target in sample_cols]
        if fixed:
            return fixed
        return sorted(raw_target_columns_from_suffixes(sample))
    raise ValueError(mode)


def all_target_columns(sample: dict[str, str]) -> set[str]:
    targets = set()
    for col in sample:
        if col.endswith("_present"):
            base = col.removesuffix("_present")
            targets.update({base, col, f"{base}_log1p"})
        elif col.endswith("_log1p"):
            base = col.removesuffix("_log1p")
            targets.update({base, f"{base}_present", col})
    targets.update(ALL_TARGETS)
    return {col for col in targets if col in sample}


def raw_target_columns_from_suffixes(sample: dict[str, str]) -> set[str]:
    raw_targets = set()
    for col in sample:
        if col.endswith("_present"):
            raw_targets.add(col.removesuffix("_present"))
        elif col.endswith("_log1p"):
            raw_targets.add(col.removesuffix("_log1p"))
    return {col for col in raw_targets if col in sample}


def infer_feature_columns(
    rows: list[dict[str, str]],
    target_cols: list[str],
    all_target_cols: set[str],
    feature_mode: str,
    grid_size: str,
    include_time_features: bool,
    include_location_features: bool,
    include_product_features: bool,
    include_quality_features: bool,
    include_gear: bool,
) -> list[str]:
    sample = rows[0]
    target_set = set(target_cols) | all_target_cols
    cols = []
    for col in sample:
        if col in DROP_COLUMNS or col in target_set:
            continue
        if include_feature(
            col,
            feature_mode,
            grid_size,
            include_time_features,
            include_location_features,
            include_product_features,
            include_quality_features,
            include_gear,
        ):
            cols.append(col)
    if not cols:
        raise SystemExit(
            "No feature columns selected. For --feature-mode covariates_only, "
            "add --include-time-features and/or --include-location-features."
        )
    return cols


def include_feature(
    col: str,
    feature_mode: str,
    grid_size: str,
    include_time_features: bool,
    include_location_features: bool,
    include_product_features: bool,
    include_quality_features: bool,
    include_gear: bool,
) -> bool:
    if include_time_features and col in {"fish_year", "fish_month", "fish_dayofyear"}:
        return True
    if include_location_features and col in {"fish_lat", "fish_lon"}:
        return True
    if include_product_features and col in {
        "product_time_gap_days",
        "product_before_fish",
        "product_dayofyear",
        "nearest_pixel_distance_km",
        "nearest_pixel_lat",
        "nearest_pixel_lon",
    }:
        return True
    if include_quality_features and grid_quality_feature(col, grid_size):
        return True
    if include_gear and col == "gear":
        return True
    if feature_mode == "covariates_only":
        return False
    if feature_mode == "full":
        return reflectance_mean_feature(col, grid_size)
    raise ValueError(feature_mode)


def reflectance_mean_feature(col: str, grid_size: str) -> bool:
    if grid_size == "all":
        return col.endswith("_mean_1x1") or col.endswith("_mean_3x3") or col.endswith("_mean_5x5")
    return col.endswith(f"_mean_{grid_size}")


def grid_quality_feature(col: str, grid_size: str) -> bool:
    if grid_size == "all":
        return any(
            col in {f"window_rows_{size}", f"window_cols_{size}", f"valid_fraction_{size}"}
            for size in ("1x1", "3x3", "5x5")
        )
    return col in {f"window_rows_{grid_size}", f"window_cols_{grid_size}", f"valid_fraction_{grid_size}"}


def split_by_year(
    rows: list[dict[str, str]],
    val_year: int,
    test_year: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    train = []
    val = []
    test = []
    for row in rows:
        year = int(row["fish_year"])
        if year == test_year:
            test.append(row)
        elif year == val_year:
            val.append(row)
        else:
            train.append(row)
    return train, val, test


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def train_one_target(
    cb,
    target: str,
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    feature_cols: list[str],
    cat_features: list[str],
    args: argparse.Namespace,
    run_dir: Path,
):
    is_classifier = target.endswith("_present")
    model_cls = cb.CatBoostClassifier if is_classifier else cb.CatBoostRegressor
    loss_function = "Logloss" if is_classifier else "RMSE"
    eval_metric = "AUC" if is_classifier else "RMSE"

    train_pool = make_pool(cb, train_rows, feature_cols, target, cat_features)
    val_pool = make_pool(cb, val_rows, feature_cols, target, cat_features)
    test_pool = make_pool(cb, test_rows, feature_cols, target, cat_features) if test_rows else None

    model = model_cls(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function=loss_function,
        eval_metric=eval_metric,
        random_seed=args.seed,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose_every,
        train_dir=str(run_dir / f"catboost_info_{target}"),
        allow_writing_files=True,
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    metrics = {
        "best_iteration": model.get_best_iteration(),
        "best_score": model.get_best_score(),
        "validation": evaluate_model(model, val_pool, is_classifier),
    }
    if test_pool is not None:
        metrics["test"] = evaluate_model(model, test_pool, is_classifier)

    save_feature_importance(model, feature_cols, run_dir / f"{target}_feature_importance.csv")
    shap_rows = top_shap_rows(
        model,
        val_pool,
        target,
        feature_cols,
        args.shap_top_n,
    )
    print(json.dumps(metrics, indent=2))
    return model, metrics, shap_rows


def make_pool(cb, rows: list[dict[str, str]], feature_cols: list[str], target: str, cat_features: list[str]):
    X = [[parse_feature(row.get(col, ""), col) for col in feature_cols] for row in rows]
    y = [float(row[target] or 0.0) for row in rows]
    cat_indices = [feature_cols.index(col) for col in cat_features]
    return cb.Pool(X, label=y, feature_names=feature_cols, cat_features=cat_indices)


def parse_feature(value: str, col: str):
    if col in CAT_FEATURES:
        return value or "NA"
    if value in ("", "NA", "nan", "NaN"):
        return math.nan
    return float(value)


def evaluate_model(model, pool, is_classifier: bool) -> dict[str, float]:
    if pool.num_row() == 0:
        return {}
    labels = pool.get_label()
    preds = model.predict_proba(pool)[:, 1] if is_classifier else model.predict(pool)
    if is_classifier:
        return binary_metrics(labels, preds)
    return regression_metrics(labels, preds)


def binary_metrics(y_true, y_score) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    metrics = {"average_precision": float(average_precision_score(y_true, y_score))}
    if len(set(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mse = mean_squared_error(y_true, y_pred)
    return {
        "rmse": float(math.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_feature_importance(model, feature_cols: list[str], path: Path) -> None:
    importances = model.get_feature_importance()
    rows = sorted(zip(feature_cols, importances), key=lambda item: item[1], reverse=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "importance"])
        writer.writerows(rows)


def top_shap_rows(
    model,
    pool,
    target: str,
    feature_cols: list[str],
    top_n: int,
) -> list[dict[str, object]]:
    if top_n <= 0 or pool.num_row() == 0:
        return []

    import numpy as np

    shap_values = np.asarray(model.get_feature_importance(data=pool, type="ShapValues"))
    if shap_values.ndim == 3:
        # Multiclass-shaped output: average over classes, then drop expected-value column.
        shap_values = shap_values[:, :, :-1].mean(axis=1)
    else:
        shap_values = shap_values[:, :-1]

    mean_abs = np.nanmean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "target": target,
            "rank": rank,
            "feature": feature_cols[int(idx)],
            "mean_abs_shap": float(mean_abs[int(idx)]),
        })
    return rows


def summary_row(
    target: str,
    train_rows: int,
    val_rows: int,
    test_rows: int,
    metrics: dict[str, object],
) -> dict[str, object]:
    validation = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "target": target,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "best_iteration": metrics.get("best_iteration"),
        "val_roc_auc": validation.get("roc_auc") if isinstance(validation, dict) else None,
        "test_roc_auc": test.get("roc_auc") if isinstance(test, dict) else None,
        "val_average_precision": validation.get("average_precision") if isinstance(validation, dict) else None,
        "test_average_precision": test.get("average_precision") if isinstance(test, dict) else None,
        "val_r2": validation.get("r2") if isinstance(validation, dict) else None,
        "test_r2": test.get("r2") if isinstance(test, dict) else None,
    }


def print_summary_table(rows: list[dict[str, object]], target_mode: str) -> None:
    if target_mode == "presence":
        columns = [
            "target",
            "train_rows",
            "val_rows",
            "test_rows",
            "best_iteration",
            "val_roc_auc",
            "test_roc_auc",
            "val_average_precision",
            "test_average_precision",
        ]
        labels = {
            "target": "target",
            "train_rows": "train",
            "val_rows": "val",
            "test_rows": "test",
            "best_iteration": "best_iter",
            "val_roc_auc": "val_auc",
            "test_roc_auc": "test_auc",
            "val_average_precision": "val_ap",
            "test_average_precision": "test_ap",
        }
    else:
        columns = ["target", "train_rows", "val_rows", "test_rows", "best_iteration", "val_r2", "test_r2"]
        labels = {
            "target": "target",
            "train_rows": "train",
            "val_rows": "val",
            "test_rows": "test",
            "best_iteration": "best_iter",
            "val_r2": "val_r2",
            "test_r2": "test_r2",
        }

    rendered = [{col: format_summary_value(row.get(col)) for col in columns} for row in rows]
    widths = {
        col: max(len(labels[col]), *(len(row[col]) for row in rendered))
        for col in columns
    }
    print("\n=== Summary ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def save_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "target",
        "train_rows",
        "val_rows",
        "test_rows",
        "best_iteration",
        "val_roc_auc",
        "test_roc_auc",
        "val_average_precision",
        "test_average_precision",
        "val_r2",
        "test_r2",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_shap_table(rows: list[dict[str, object]]) -> None:
    columns = ["target", "rank", "feature", "mean_abs_shap"]
    labels = {
        "target": "target",
        "rank": "rank",
        "feature": "feature",
        "mean_abs_shap": "mean_abs_shap",
    }
    rendered = [{col: format_summary_value(row.get(col)) for col in columns} for row in rows]
    widths = {
        col: max(len(labels[col]), *(len(row[col]) for row in rendered))
        for col in columns
    }
    print("\n=== Top SHAP Features ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def save_shap_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["target", "rank", "feature", "mean_abs_shap"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_summary_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def save_feature_list(path: Path, feature_cols: list[str], cat_features: list[str]) -> None:
    with path.open("w") as f:
        f.write("feature_columns\n")
        for col in feature_cols:
            marker = " categorical" if col in cat_features else ""
            f.write(f"{col}{marker}\n")


def make_run_dir(base: Path) -> Path:
    run_dir = base / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=INPUT_CSV)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument(
        "--target-mode",
        choices=["presence", "log_count", "raw_count"],
        default="log_count",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["full", "covariates_only"],
        default="full",
    )
    parser.add_argument(
        "--grid-size",
        choices=["1x1", "3x3", "5x5", "all"],
        default="5x5",
        help="Reflectance mean grid to use for full satellite features.",
    )
    parser.add_argument(
        "--include-time-features",
        action="store_true",
        help="Add fish_year and fish_dayofyear.",
    )
    parser.add_argument(
        "--include-location-features",
        action="store_true",
        help="Add fish_lat and fish_lon.",
    )
    parser.add_argument(
        "--include-product-features",
        action="store_true",
        help="Add satellite timing and nearest-pixel metadata.",
    )
    parser.add_argument(
        "--include-quality-features",
        action="store_true",
        help="Add window size and valid-fraction columns for the selected grid.",
    )
    parser.add_argument(
        "--include-gear",
        action="store_true",
        help="Add FWC gear as a categorical feature.",
    )
    parser.add_argument("--valid-column", default="valid_fraction_5x5")
    parser.add_argument("--min-valid-fraction", type=float, default=0.8)
    parser.add_argument("--val-year", type=int, default=2022)
    parser.add_argument("--test-year", type=int, default=2023)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-rows", type=int)
    parser.add_argument(
        "--shap-top-n",
        type=int,
        default=3,
        help="Print/save the top N mean absolute SHAP features per target. Use 0 to skip.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
