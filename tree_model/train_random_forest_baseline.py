#!/usr/bin/env python3
"""Train Random Forest baselines from the tree-model fish feature table."""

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

from train_catboost_baseline import (  # noqa: E402
    INPUT_CSV,
    RUNS_DIR,
    CAT_FEATURES,
    add_derived_columns,
    binary_metrics,
    filter_rows,
    format_summary_value,
    infer_feature_columns,
    read_rows,
    regression_metrics,
    split_by_year,
    target_columns,
)


def main() -> None:
    args = parse_args()
    sklearn = import_sklearn()
    rows = read_rows(args.input_csv)
    if not rows:
        raise SystemExit(f"No rows found in {args.input_csv}")

    add_derived_columns(rows)
    rows = filter_rows(rows, args.min_valid_fraction)
    if args.limit_rows:
        rows = rows[: args.limit_rows]
    if not rows:
        raise SystemExit("No rows left after filtering.")

    target_cols = target_columns(args.target_mode)
    feature_cols = infer_feature_columns(
        rows,
        target_cols,
        args.feature_mode,
        args.include_time_features,
        args.include_location_features,
    )
    cat_features = [col for col in CAT_FEATURES if col in feature_cols]
    train_rows, val_rows, test_rows = split_by_year(rows, args.val_year, args.test_year)

    run_dir = make_run_dir(args.out_dir)
    save_feature_list(run_dir / "feature_columns.txt", feature_cols, cat_features)

    print(f"Rows after filtering: {len(rows):,}")
    print(f"Model: random_forest")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Include time features: {args.include_time_features}")
    print(f"Include location features: {args.include_location_features}")
    print(f"Quality filter: valid_fraction_5x5 >= {args.min_valid_fraction:g}")
    print(f"Train/val/test rows: {len(train_rows):,}/{len(val_rows):,}/{len(test_rows):,}")
    print(f"Feature columns: {len(feature_cols):,}")
    print(f"Categorical features: {cat_features}")
    print(f"Targets: {target_cols}")
    print(f"Run dir: {run_dir}")

    all_metrics = {}
    summary_rows = []
    for target in target_cols:
        print(f"\n=== Training target: {target} ===")
        model, metrics = train_one_target(
            sklearn,
            target,
            train_rows,
            val_rows,
            test_rows,
            feature_cols,
            cat_features,
            args,
        )
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, len(train_rows), len(val_rows), len(test_rows), metrics))
        save_pickle(model, run_dir / f"{target}.joblib")

    with (run_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)
    if summary_rows:
        print_summary_table(summary_rows, args.target_mode)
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
):
    is_classifier = target.endswith("_present")
    model = make_model(sklearn, feature_cols, cat_features, is_classifier, args)
    x_train = make_matrix(train_rows, feature_cols)
    y_train = [float(row[target] or 0.0) for row in train_rows]
    x_val = make_matrix(val_rows, feature_cols)
    y_val = [float(row[target] or 0.0) for row in val_rows]
    x_test = make_matrix(test_rows, feature_cols)
    y_test = [float(row[target] or 0.0) for row in test_rows]

    model.fit(x_train, y_train)
    metrics = {
        "n_estimators": args.n_estimators,
        "validation": evaluate_model(model, x_val, y_val, is_classifier),
    }
    if test_rows:
        metrics["test"] = evaluate_model(model, x_test, y_test, is_classifier)
    print(json.dumps(metrics, indent=2))
    return model, metrics


def make_model(sklearn, feature_cols: list[str], cat_features: list[str], is_classifier: bool, args: argparse.Namespace):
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
    model_cls = (
        sklearn["ensemble"].RandomForestClassifier
        if is_classifier
        else sklearn["ensemble"].RandomForestRegressor
    )
    model_kwargs = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "max_features": args.max_features,
        "n_jobs": args.n_jobs,
        "random_state": args.seed,
    }
    if is_classifier and args.balance_classes:
        model_kwargs["class_weight"] = "balanced_subsample"
    model = model_cls(**model_kwargs)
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


def evaluate_model(model, x_rows, y_true, is_classifier: bool) -> dict[str, float]:
    if not y_true:
        return {}
    if is_classifier:
        if len(set(y_true)) < 2:
            return {}
        preds = model.predict_proba(x_rows)[:, 1]
        return binary_metrics(y_true, preds)
    preds = model.predict(x_rows)
    return regression_metrics(y_true, preds)


def save_pickle(model, path: Path) -> None:
    try:
        import joblib

        joblib.dump(model, path)
    except ImportError:
        pass


def summary_row(target: str, train_rows: int, val_rows: int, test_rows: int, metrics: dict[str, object]) -> dict[str, object]:
    validation = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "target": target,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "n_estimators": metrics.get("n_estimators"),
        "val_roc_auc": validation.get("roc_auc") if isinstance(validation, dict) else None,
        "test_roc_auc": test.get("roc_auc") if isinstance(test, dict) else None,
        "val_average_precision": validation.get("average_precision") if isinstance(validation, dict) else None,
        "test_average_precision": test.get("average_precision") if isinstance(test, dict) else None,
        "val_r2": validation.get("r2") if isinstance(validation, dict) else None,
        "test_r2": test.get("r2") if isinstance(test, dict) else None,
    }


def print_summary_table(rows: list[dict[str, object]], target_mode: str) -> None:
    if target_mode == "presence":
        columns = ["target", "train_rows", "val_rows", "test_rows", "n_estimators", "val_roc_auc", "test_roc_auc", "val_average_precision", "test_average_precision"]
        labels = {"target": "target", "train_rows": "train", "val_rows": "val", "test_rows": "test", "n_estimators": "trees", "val_roc_auc": "val_auc", "test_roc_auc": "test_auc", "val_average_precision": "val_ap", "test_average_precision": "test_ap"}
    else:
        columns = ["target", "train_rows", "val_rows", "test_rows", "n_estimators", "val_r2", "test_r2"]
        labels = {"target": "target", "train_rows": "train", "val_rows": "val", "test_rows": "test", "n_estimators": "trees", "val_r2": "val_r2", "test_r2": "test_r2"}
    rendered = [{col: format_summary_value(row.get(col)) for col in columns} for row in rows]
    widths = {col: max(len(labels[col]), *(len(row[col]) for row in rendered)) for col in columns}
    print("\n=== Summary ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def save_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["target", "train_rows", "val_rows", "test_rows", "n_estimators", "val_roc_auc", "test_roc_auc", "val_average_precision", "test_average_precision", "val_r2", "test_r2"]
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
    parser.add_argument("--target-mode", choices=["presence", "log_count", "raw_count"], default="log_count")
    parser.add_argument("--feature-mode", choices=["full", "covariates_only"], default="full")
    parser.add_argument("--include-time-features", action="store_true")
    parser.add_argument("--include-location-features", action="store_true")
    parser.add_argument("--min-valid-fraction", type=float, default=0.8)
    parser.add_argument("--val-year", type=int, default=2022)
    parser.add_argument("--test-year", type=int, default=2023)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--max-features", default="sqrt")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--balance-classes", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-rows", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    main()
