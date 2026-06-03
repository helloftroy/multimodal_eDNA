#!/usr/bin/env python3
"""Train Random Forest regressors for physiochem targets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
CATBOOST_DIR = MODEL_DIR / "catboost"
sys.path.insert(0, str(CATBOOST_DIR))

from train_catboost_physiochem import (  # noqa: E402
    INPUT_CSV,
    RUNS_DIR,
    TARGET_COLUMNS,
    CAT_FEATURES,
    filter_rows,
    fit_target_transform,
    format_summary_value,
    infer_feature_columns,
    inverse_transform_target,
    read_rows,
    regression_metrics,
    rows_with_target,
    save_split_info,
    split_rows,
    transform_target,
)


def main() -> None:
    args = parse_args()
    sklearn = import_sklearn()
    rows = read_rows(args.input_csv)
    if not rows:
        raise SystemExit(f"No rows found in {args.input_csv}")

    rows = filter_rows(rows, args.min_valid_fraction, args.valid_column)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    if not rows:
        raise SystemExit("No rows left after filtering.")

    target_cols = args.targets or TARGET_COLUMNS
    feature_cols = infer_feature_columns(
        rows,
        target_cols,
        args.feature_mode,
        args.include_time_features,
        args.include_location_features,
    )
    cat_features = [col for col in CAT_FEATURES if col in feature_cols]
    train_rows, val_rows, test_rows, split_info = split_rows(rows, args)

    run_dir = make_run_dir(args.out_dir)
    save_feature_list(run_dir / "feature_columns.txt", feature_cols, cat_features)
    save_split_info(split_info, run_dir / "split_info.json")

    print(f"Rows after feature-quality filtering: {len(rows):,}")
    print("Model: random_forest")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Include time features: {args.include_time_features}")
    print(f"Include location features: {args.include_location_features}")
    print(f"Quality filter: {args.valid_column} >= {args.min_valid_fraction:g}")
    print(f"Split mode: {split_info['mode']}")
    print(f"Train/val/test rows before target-specific missingness: {len(train_rows):,}/{len(val_rows):,}/{len(test_rows):,}")
    print(f"Feature columns: {len(feature_cols):,}")
    print(f"Categorical features: {cat_features}")
    print(f"Targets: {target_cols}")
    print(f"Drop exact-zero target values: {args.drop_zero_targets}")
    print(f"Target transform: {args.target_transform}")
    print(f"Run dir: {run_dir}")

    all_metrics = {}
    summary_rows = []
    for target in target_cols:
        target_train = rows_with_target(train_rows, target, args.drop_zero_targets)
        target_val = rows_with_target(val_rows, target, args.drop_zero_targets)
        target_test = rows_with_target(test_rows, target, args.drop_zero_targets)
        if len(target_train) < args.min_train_rows or len(target_val) < args.min_eval_rows:
            print(
                f"\n=== Skipping {target}: "
                f"{len(target_train):,} train / {len(target_val):,} val rows ==="
            )
            continue

        print(f"\n=== Training target: {target} ===")
        print(f"Target rows train/val/test: {len(target_train):,}/{len(target_val):,}/{len(target_test):,}")
        model, metrics = train_one_target(
            sklearn,
            target,
            target_train,
            target_val,
            target_test,
            feature_cols,
            cat_features,
            args,
            run_dir,
        )
        all_metrics[target] = metrics
        summary_rows.append({
            "target": target,
            "train_rows": len(target_train),
            "val_rows": len(target_val),
            "test_rows": len(target_test),
            "n_estimators": metrics.get("n_estimators"),
            "val_r2": metrics.get("validation", {}).get("r2"),
            "test_r2": metrics.get("test", {}).get("r2"),
        })
        save_pickle(model, run_dir / f"{target}.joblib")

    with (run_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)
    if summary_rows:
        print_summary_table(summary_rows)
        save_summary_table(summary_rows, run_dir / "summary.csv")
    print(f"\nSaved metrics: {run_dir / 'metrics.json'}")


def import_sklearn():
    try:
        from sklearn import compose, ensemble, impute, pipeline, preprocessing

        return {
            "compose": compose,
            "ensemble": ensemble,
            "impute": impute,
            "pipeline": pipeline,
            "preprocessing": preprocessing,
        }
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is not installed. Try:\n"
            "  python -m pip install scikit-learn joblib"
        ) from exc


def train_one_target(
    sklearn,
    target: str,
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    feature_cols: list[str],
    cat_features: list[str],
    args: argparse.Namespace,
    run_dir: Path,
):
    target_transform = fit_target_transform(train_rows, target, args.target_transform)
    save_target_transform(target_transform, run_dir / f"{target}_target_transform.json")

    model = make_model(sklearn, feature_cols, cat_features, args)
    x_train = make_matrix(train_rows, feature_cols)
    y_train = [transform_target(float(row[target]), target_transform) for row in train_rows]
    x_val = make_matrix(val_rows, feature_cols)
    x_test = make_matrix(test_rows, feature_cols)

    model.fit(x_train, y_train)
    metrics = {
        "n_estimators": args.n_estimators,
        "target_transform": target_transform,
        "validation": evaluate_model(model, x_val, val_rows, target, target_transform),
    }
    if test_rows:
        metrics["test"] = evaluate_model(model, x_test, test_rows, target, target_transform)
    print(json.dumps(metrics, indent=2))
    return model, metrics


def make_model(sklearn, feature_cols: list[str], cat_features: list[str], args: argparse.Namespace):
    cat_feature_set = set(cat_features)
    numeric_indices = [idx for idx, col in enumerate(feature_cols) if col not in cat_feature_set]
    categorical_indices = [idx for idx, col in enumerate(feature_cols) if col in cat_feature_set]
    numeric_pipeline = sklearn["pipeline"].Pipeline([
        ("imputer", sklearn["impute"].SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = sklearn["pipeline"].Pipeline([
        ("imputer", sklearn["impute"].SimpleImputer(strategy="constant", fill_value="NA")),
        ("onehot", make_onehot_encoder(sklearn)),
    ])
    preprocessor = sklearn["compose"].ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_indices),
        ("categorical", categorical_pipeline, categorical_indices),
    ])
    model = sklearn["ensemble"].RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        n_jobs=args.n_jobs,
        random_state=args.seed,
    )
    return sklearn["pipeline"].Pipeline([
        ("preprocess", preprocessor),
        ("model", model),
    ])


def make_onehot_encoder(sklearn):
    try:
        return sklearn["preprocessing"].OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return sklearn["preprocessing"].OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_matrix(rows: list[dict[str, str]], feature_cols: list[str]) -> list[list[object]]:
    return [[parse_feature(row.get(col, ""), col) for col in feature_cols] for row in rows]


def parse_feature(value: str, col: str):
    if col in CAT_FEATURES:
        return value or "NA"
    if value in ("", "NA", "nan", "NaN"):
        return math.nan
    return float(value)


def evaluate_model(
    model,
    x_rows,
    rows: list[dict[str, str]],
    target: str,
    target_transform: dict[str, float | str],
) -> dict[str, float]:
    if not rows:
        return {}
    labels = [float(row[target]) for row in rows]
    preds = [
        inverse_transform_target(float(value), target_transform)
        for value in model.predict(x_rows)
    ]
    return regression_metrics(labels, preds)


def save_target_transform(target_transform: dict[str, float | str], path: Path) -> None:
    with path.open("w") as f:
        json.dump(target_transform, f, indent=2)


def save_pickle(model, path: Path) -> None:
    try:
        import joblib

        joblib.dump(model, path)
    except ImportError:
        pass


def print_summary_table(rows: list[dict[str, object]]) -> None:
    columns = ["target", "train_rows", "val_rows", "test_rows", "n_estimators", "val_r2", "test_r2"]
    labels = {
        "target": "target",
        "train_rows": "train",
        "val_rows": "val",
        "test_rows": "test",
        "n_estimators": "trees",
        "val_r2": "val_r2",
        "test_r2": "test_r2",
    }
    rendered = [{col: format_summary_value(row.get(col)) for col in columns} for row in rows]
    widths = {col: max(len(labels[col]), *(len(row[col]) for row in rendered)) for col in columns}
    print("\n=== Summary ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def save_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["target", "train_rows", "val_rows", "test_rows", "n_estimators", "val_r2", "test_r2"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_feature_list(path: Path, feature_cols: list[str], cat_features: list[str]) -> None:
    with path.open("w") as f:
        f.write("feature_columns\n")
        for col in feature_cols:
            marker = " categorical" if col in cat_features else ""
            f.write(f"{col}{marker}\n")


def make_run_dir(base: Path) -> Path:
    run_dir = base / "random_forest" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=INPUT_CSV)
    parser.add_argument("--out-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--targets", nargs="+", choices=TARGET_COLUMNS)
    parser.add_argument(
        "--feature-mode",
        choices=[
            "covariates_only",
            "edna_only",
            "satellite_1x1",
            "satellite_3x3",
            "satellite_5x5",
            "satellite_all",
            "satellite_edna_5x5",
            "satellite_edna_all",
            "context_5x5",
            "context_all",
            "context_edna_5x5",
            "context_edna_all",
        ],
        default="satellite_5x5",
    )
    parser.add_argument("--valid-column", default="valid_fraction_5x5")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument("--include-time-features", action="store_true")
    parser.add_argument("--include-location-features", action="store_true")
    parser.add_argument("--target-transform", choices=["zscore", "none"], default="zscore")
    parser.add_argument(
        "--keep-zero-targets",
        action="store_false",
        dest="drop_zero_targets",
        help="Keep exact-zero target values instead of treating them as missing.",
    )
    parser.add_argument("--min-train-rows", type=int, default=100)
    parser.add_argument("--min-eval-rows", type=int, default=20)
    parser.add_argument("--split-mode", choices=["year", "grouped-random"], default="grouped-random")
    parser.add_argument("--split-group-by", choices=["sample_date", "sample_date_location"], default="sample_date")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--val-year", type=int, default=2022)
    parser.add_argument("--test-year", type=int, default=2023)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--max-features", default="sqrt")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-rows", type=int)
    parser.set_defaults(drop_zero_targets=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
