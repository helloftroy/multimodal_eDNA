#!/usr/bin/env python3
"""Train CatBoost regressors for physiochem targets from OLCI summary features."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from datetime import datetime
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODEL_DIR / "data"
INPUT_CSV = DATA_DIR / "physiochem_combined_surface_training_table.csv"
RUNS_DIR = MODEL_DIR / "runs"
PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_16S_TAXONOMY = PROJECT_DIR / "eDNA" / "seusmbon_P01to41_16S_taxonomy.tsv"
DEFAULT_18S_TAXONOMY = PROJECT_DIR / "eDNA" / "seusmbon_P01to41_18S_taxonomy.tsv"

TARGET_COLUMNS = [
    "temp",
    "sal",
    "o2_ctd",
    "nh4",
    "po4",
    "no3_no2",
    "no3",
    "no2",
    "si",
    "chl",
    "pheo",
]

DROP_COLUMNS = {
    "sample_id",
    "sample_time",
    "product_name",
    "product_start_utc",
    *TARGET_COLUMNS,
}
CAT_FEATURES = ["depth_class", "cruise_id", "product_before_sample"]


def main() -> None:
    args = parse_args()
    cb = import_catboost()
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
    print(f"Feature mode: {args.feature_mode}")
    print(f"Include time features: {args.include_time_features}")
    print(f"Include location features: {args.include_location_features}")
    print(f"Quality filter: {args.valid_column} >= {args.min_valid_fraction:g}")
    print(f"Split mode: {split_info['mode']}")
    if split_info["mode"] == "year":
        print(f"Validation year: {split_info['val_year']}; test year: {split_info['test_year']}")
    else:
        print(
            f"Grouped random split: group={split_info['group_by']}, "
            f"val={split_info['val_fraction']:.3g}, test={split_info['test_fraction']:.3g}, "
            f"seed={split_info['seed']}"
        )
        print(
            f"Split groups train/val/test: "
            f"{split_info['train_groups']:,}/{split_info['val_groups']:,}/{split_info['test_groups']:,}"
        )
    print(f"Train/val/test rows before target-specific missingness: {len(train_rows):,}/{len(val_rows):,}/{len(test_rows):,}")
    print(f"Feature columns: {len(feature_cols):,}")
    print(f"Categorical features: {cat_features}")
    print(f"Targets: {target_cols}")
    print(f"Drop exact-zero target values: {args.drop_zero_targets}")
    print(f"Target transform: {args.target_transform}")
    print(f"Run dir: {run_dir}")

    all_metrics = {}
    summary_rows = []
    shap_summary_rows = []
    taxonomy_by_feature = load_taxonomy_maps(args.taxonomy_16s, args.taxonomy_18s)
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
            cb,
            target,
            target_train,
            target_val,
            target_test,
            feature_cols,
            cat_features,
            args,
            run_dir,
            taxonomy_by_feature,
        )
        all_metrics[target] = metrics
        shap_summary_rows.extend(metrics.get("top_shap_features", []))
        summary_rows.append({
            "target": target,
            "train_rows": len(target_train),
            "val_rows": len(target_val),
            "test_rows": len(target_test),
            "best_iteration": metrics.get("best_iteration"),
            "val_r2": metrics.get("validation", {}).get("r2"),
            "test_r2": metrics.get("test", {}).get("r2"),
        })
        model.save_model(run_dir / f"{target}.cbm")

    with (run_dir / "metrics.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)
    if summary_rows:
        print_summary_table(summary_rows)
        save_summary_table(summary_rows, run_dir / "summary.csv")
    if shap_summary_rows:
        print_shap_summary_table(shap_summary_rows, args.top_shap_features)
        save_shap_summary_table(shap_summary_rows, run_dir / "shap_summary.csv")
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
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def filter_rows(rows: list[dict[str, str]], min_valid_fraction: float, valid_column: str) -> list[dict[str, str]]:
    kept = []
    for row in rows:
        try:
            valid_fraction = float(row.get(valid_column, "0") or 0)
        except ValueError:
            valid_fraction = 0.0
        if valid_fraction >= min_valid_fraction:
            kept.append(row)
    return kept


def rows_with_target(rows: list[dict[str, str]], target: str, drop_zero_targets: bool) -> list[dict[str, str]]:
    kept = []
    for row in rows:
        value = row.get(target, "")
        if not is_number(value):
            continue
        if drop_zero_targets and float(value) == 0.0:
            continue
        kept.append(row)
    return kept


def infer_feature_columns(
    rows: list[dict[str, str]],
    target_cols: list[str],
    feature_mode: str,
    include_time_features: bool,
    include_location_features: bool,
) -> list[str]:
    target_set = set(target_cols) | set(TARGET_COLUMNS)
    cols = []
    for col in rows[0]:
        if col in DROP_COLUMNS or col in target_set:
            continue
        if include_feature(col, feature_mode, include_time_features, include_location_features):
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
    include_time_features: bool,
    include_location_features: bool,
) -> bool:
    if include_time_features and col in {"sample_year", "sample_dayofyear"}:
        return True
    if include_location_features and col in {"lat", "lon"}:
        return True

    if feature_mode == "covariates_only":
        return False

    satellite_1x1 = col.endswith("_mean_1x1") or col == "valid_fraction_1x1"
    satellite_3x3 = col.endswith("_mean_3x3") or col == "valid_fraction_3x3"
    satellite_5x5 = col.endswith("_mean_5x5") or col == "valid_fraction_5x5"
    edna = edna_feature(col)
    satellite_all = reflectance_mean_feature(col) or col in {
        "valid_fraction_1x1",
        "valid_fraction_3x3",
        "valid_fraction_5x5",
    }
    if feature_mode == "edna_only":
        return edna
    if feature_mode == "satellite_1x1":
        return satellite_1x1
    if feature_mode == "satellite_3x3":
        return satellite_3x3
    if feature_mode == "satellite_5x5":
        return satellite_5x5
    if feature_mode == "satellite_all":
        return satellite_all
    if feature_mode == "satellite_edna_5x5":
        return satellite_5x5 or edna
    if feature_mode == "satellite_edna_all":
        return satellite_all or edna
    if feature_mode == "context_5x5":
        return satellite_5x5 or col in context_feature_columns("5x5")
    if feature_mode == "context_all":
        return satellite_all or col in context_feature_columns("all")
    if feature_mode == "context_edna_5x5":
        return satellite_5x5 or edna or col in context_feature_columns("5x5")
    if feature_mode == "context_edna_all":
        return satellite_all or edna or col in context_feature_columns("all")
    raise ValueError(feature_mode)


def context_feature_columns(mode: str) -> set[str]:
    cols = {
        "sample_year",
        "sample_month",
        "sample_dayofyear",
        "lat",
        "lon",
        "depth",
        "depth_class",
        "cruise_id",
        "product_time_gap_days",
        "product_before_sample",
        "nearest_pixel_distance_km",
        "nearest_pixel_lat",
        "nearest_pixel_lon",
        "product_dayofyear",
        "window_rows_5x5",
        "window_cols_5x5",
        "valid_fraction_5x5",
    }
    if mode == "all":
        cols |= {
            "window_rows_1x1",
            "window_cols_1x1",
            "valid_fraction_1x1",
            "window_rows_3x3",
            "window_cols_3x3",
            "valid_fraction_3x3",
        }
    return cols


def reflectance_mean_feature(col: str) -> bool:
    return col.endswith("_mean_1x1") or col.endswith("_mean_3x3") or col.endswith("_mean_5x5")


def edna_feature(col: str) -> bool:
    return col.startswith("16s_asv_") or col.startswith("18s_asv_")


def split_rows(
    rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, object]]:
    if args.split_mode == "year":
        train, val, test = split_by_year(rows, args.val_year, args.test_year)
        split_info = {
            "mode": "year",
            "val_year": args.val_year,
            "test_year": args.test_year,
            "train_rows": len(train),
            "val_rows": len(val),
            "test_rows": len(test),
        }
        return train, val, test, split_info
    if args.split_mode == "grouped-random":
        return split_grouped_random(
            rows,
            args.split_group_by,
            args.val_fraction,
            args.test_fraction,
            args.seed,
        )
    raise ValueError(args.split_mode)


def split_by_year(
    rows: list[dict[str, str]],
    val_year: int,
    test_year: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    train = []
    val = []
    test = []
    for row in rows:
        year = int(row["sample_year"])
        if year == test_year:
            test.append(row)
        elif year == val_year:
            val.append(row)
        else:
            train.append(row)
    return train, val, test


def split_grouped_random(
    rows: list[dict[str, str]],
    group_by: str,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, object]]:
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise SystemExit("--val-fraction and --test-fraction must be positive and sum to less than 1.")

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(split_group_key(row, group_by), []).append(row)

    group_items = list(groups.items())
    random.Random(seed).shuffle(group_items)

    total_rows = len(rows)
    target_test_rows = total_rows * test_fraction
    target_val_rows = total_rows * val_fraction
    test_items, remaining_items = take_groups_until(group_items, target_test_rows)
    val_items, train_items = take_groups_until(remaining_items, target_val_rows)

    train = flatten_group_items(train_items)
    val = flatten_group_items(val_items)
    test = flatten_group_items(test_items)
    split_info = {
        "mode": "grouped-random",
        "group_by": group_by,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "seed": seed,
        "total_groups": len(groups),
        "train_groups": len(train_items),
        "val_groups": len(val_items),
        "test_groups": len(test_items),
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
    }
    return train, val, test, split_info


def take_groups_until(
    group_items: list[tuple[str, list[dict[str, str]]]],
    target_rows: float,
) -> tuple[list[tuple[str, list[dict[str, str]]]], list[tuple[str, list[dict[str, str]]]]]:
    taken = []
    remaining = []
    count = 0
    taking = True
    for item in group_items:
        if taking:
            taken.append(item)
            count += len(item[1])
            if count >= target_rows:
                taking = False
        else:
            remaining.append(item)
    return taken, remaining


def flatten_group_items(group_items: list[tuple[str, list[dict[str, str]]]]) -> list[dict[str, str]]:
    return [row for _, group_rows in group_items for row in group_rows]


def split_group_key(row: dict[str, str], group_by: str) -> str:
    if group_by == "sample_date":
        return date_part(row.get("sample_time", ""))
    if group_by == "sample_date_location":
        return "|".join([
            date_part(row.get("sample_time", "")),
            row.get("lat", ""),
            row.get("lon", ""),
        ])
    raise ValueError(group_by)


def date_part(value: str) -> str:
    return value[:10] if value else ""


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
    taxonomy_by_feature: dict[str, str],
):
    target_transform = fit_target_transform(train_rows, target, args.target_transform)
    save_target_transform(target_transform, run_dir / f"{target}_target_transform.json")

    train_pool = make_pool(cb, train_rows, feature_cols, target, cat_features, target_transform)
    val_pool = make_pool(cb, val_rows, feature_cols, target, cat_features, target_transform)
    test_pool = make_pool(cb, test_rows, feature_cols, target, cat_features, target_transform) if test_rows else None

    model = cb.CatBoostRegressor(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="RMSE",
        eval_metric="RMSE",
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
        "target_transform": target_transform,
        "validation": evaluate_model(model, val_pool, target_transform),
    }
    if test_pool is not None:
        metrics["test"] = evaluate_model(model, test_pool, target_transform)

    save_feature_importance(model, feature_cols, run_dir / f"{target}_feature_importance.csv")
    if args.top_shap_features > 0:
        top_shap_features = compute_top_shap_features(
            model,
            val_pool,
            feature_cols,
            target,
            taxonomy_by_feature,
            args.top_shap_features,
        )
        metrics["top_shap_features"] = top_shap_features
        save_shap_summary_table(top_shap_features, run_dir / f"{target}_top_shap.csv")
    printed_metrics = dict(metrics)
    printed_metrics.pop("top_shap_features", None)
    print(json.dumps(printed_metrics, indent=2))
    return model, metrics


def make_pool(
    cb,
    rows: list[dict[str, str]],
    feature_cols: list[str],
    target: str,
    cat_features: list[str],
    target_transform: dict[str, float | str],
):
    X = [[parse_feature(row.get(col, ""), col) for col in feature_cols] for row in rows]
    y = [transform_target(float(row[target]), target_transform) for row in rows]
    cat_indices = [feature_cols.index(col) for col in cat_features]
    return cb.Pool(X, label=y, feature_names=feature_cols, cat_features=cat_indices)


def parse_feature(value: str, col: str):
    if col in CAT_FEATURES:
        return value or "NA"
    if value in ("", "NA", "nan", "NaN"):
        return math.nan
    return float(value)


def fit_target_transform(rows: list[dict[str, str]], target: str, mode: str) -> dict[str, float | str]:
    if mode == "none":
        return {"mode": "none", "mean": 0.0, "std": 1.0}

    values = [float(row[target]) for row in rows]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    std = math.sqrt(variance)
    if not math.isfinite(std) or std == 0.0:
        std = 1.0
    return {"mode": "zscore", "mean": mean, "std": std}


def transform_target(value: float, target_transform: dict[str, float | str]) -> float:
    if target_transform["mode"] == "none":
        return value
    return (value - float(target_transform["mean"])) / float(target_transform["std"])


def inverse_transform_target(value: float, target_transform: dict[str, float | str]) -> float:
    if target_transform["mode"] == "none":
        return value
    return value * float(target_transform["std"]) + float(target_transform["mean"])


def save_target_transform(target_transform: dict[str, float | str], path: Path) -> None:
    with path.open("w") as f:
        json.dump(target_transform, f, indent=2)


def evaluate_model(model, pool, target_transform: dict[str, float | str]) -> dict[str, float]:
    if pool.num_row() == 0:
        return {}
    labels = [inverse_transform_target(float(value), target_transform) for value in pool.get_label()]
    preds = [inverse_transform_target(float(value), target_transform) for value in model.predict(pool)]
    return regression_metrics(labels, preds)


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


def compute_top_shap_features(
    model,
    pool,
    feature_cols: list[str],
    target: str,
    taxonomy_by_feature: dict[str, str],
    top_n: int,
) -> list[dict[str, object]]:
    import numpy as np

    shap_values = model.get_feature_importance(pool, type="ShapValues")
    values = np.asarray(shap_values)
    if values.ndim != 2 or values.shape[1] < 2:
        return []
    feature_shap = values[:, :-1]
    mean_abs = np.nanmean(np.abs(feature_shap), axis=0)
    ranked_indices = np.argsort(mean_abs)[::-1][:top_n]
    rows = []
    for rank, idx in enumerate(ranked_indices, start=1):
        feature = feature_cols[int(idx)]
        taxonomy = taxonomy_by_feature.get(feature, "")
        rows.append({
            "target": target,
            "rank": rank,
            "feature": feature,
            "mean_abs_shap": float(mean_abs[int(idx)]),
            "label": display_feature_label(feature, taxonomy),
            "taxonomy": taxonomy,
        })
    return rows


def load_taxonomy_maps(path_16s: Path, path_18s: Path) -> dict[str, str]:
    taxonomy = {}
    taxonomy.update(load_taxonomy_map(path_16s, "16s"))
    taxonomy.update(load_taxonomy_map(path_18s, "18s"))
    return taxonomy


def load_taxonomy_map(path: Path, assay_prefix: str) -> dict[str, str]:
    if not path.exists():
        return {}
    taxonomy = {}
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            feature_id = row.get("Feature ID", "")
            taxon = row.get("Taxon", "")
            if feature_id and taxon:
                taxonomy[f"{assay_prefix}_asv_{feature_id}"] = taxon
    return taxonomy


def display_feature_label(feature: str, taxonomy: str) -> str:
    if not taxonomy:
        return feature
    name = terminal_taxon_name(taxonomy)
    return f"{name} ({feature})" if name else f"{feature}: {taxonomy}"


def terminal_taxon_name(taxonomy: str) -> str:
    parts = [part.strip() for part in taxonomy.replace(":", ";").split(";") if part.strip()]
    for part in reversed(parts):
        cleaned = part
        if "__" in cleaned:
            cleaned = cleaned.split("__", 1)[1]
        if cleaned and cleaned.lower() not in {"uncultured", "metagenome", "na", "nan"}:
            return cleaned
    return ""


def print_summary_table(rows: list[dict[str, object]]) -> None:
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
    rendered = []
    for row in rows:
        rendered.append({col: format_summary_value(row.get(col)) for col in columns})
    widths = {
        col: max(len(labels[col]), *(len(row[col]) for row in rendered))
        for col in columns
    }

    print("\n=== Summary ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def print_shap_summary_table(rows: list[dict[str, object]], top_n: int) -> None:
    columns = ["target", "rank", "mean_abs_shap", "feature", "label"]
    labels = {
        "target": "target",
        "rank": "rank",
        "mean_abs_shap": "mean_abs_shap",
        "feature": "feature",
        "label": "label",
    }
    rendered = []
    for row in rows:
        rendered.append({
            "target": str(row.get("target", "")),
            "rank": str(row.get("rank", "")),
            "mean_abs_shap": format_summary_value(row.get("mean_abs_shap")),
            "feature": str(row.get("feature", "")),
            "label": truncate_text(str(row.get("label", "")), 96),
        })
    widths = {
        col: max(len(labels[col]), *(len(row[col]) for row in rendered))
        for col in columns
    }

    print(f"\n=== Top {top_n} Mean Absolute SHAP Features ===")
    print("  ".join(labels[col].ljust(widths[col]) for col in columns))
    print("  ".join("-" * widths[col] for col in columns))
    for row in rendered:
        print("  ".join(row[col].ljust(widths[col]) for col in columns))


def save_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["target", "train_rows", "val_rows", "test_rows", "best_iteration", "val_r2", "test_r2"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_shap_summary_table(rows: list[dict[str, object]], path: Path) -> None:
    fieldnames = ["target", "rank", "feature", "mean_abs_shap", "label", "taxonomy"]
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


def truncate_text(value: str, max_len: int) -> str:
    if len(value) <= max_len:
        return value
    return value[: max_len - 3] + "..."


def save_feature_list(path: Path, feature_cols: list[str], cat_features: list[str]) -> None:
    with path.open("w") as f:
        f.write("feature_columns\n")
        for col in feature_cols:
            marker = " categorical" if col in cat_features else ""
            f.write(f"{col}{marker}\n")


def save_split_info(split_info: dict[str, object], path: Path) -> None:
    with path.open("w") as f:
        json.dump(split_info, f, indent=2)


def make_run_dir(base: Path) -> Path:
    run_dir = base / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def is_number(value: str | None) -> bool:
    if value in (None, "", "NA", "nan", "NaN"):
        return False
    try:
        float(value)
    except ValueError:
        return False
    return True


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
        help="Which feature groups to train on.",
    )
    parser.add_argument("--valid-column", default="valid_fraction_5x5")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument(
        "--include-time-features",
        action="store_true",
        help="Add sample_year and sample_dayofyear to the selected satellite/eDNA feature set.",
    )
    parser.add_argument(
        "--include-location-features",
        action="store_true",
        help="Add lat and lon to the selected satellite/eDNA feature set.",
    )
    parser.add_argument(
        "--target-transform",
        choices=["zscore", "none"],
        default="zscore",
        help="Normalize target labels during training. Metrics are reported after inverse-transforming predictions.",
    )
    parser.add_argument(
        "--keep-zero-targets",
        action="store_false",
        dest="drop_zero_targets",
        help="Keep exact-zero target values instead of treating them as missing.",
    )
    parser.add_argument("--min-train-rows", type=int, default=100)
    parser.add_argument("--min-eval-rows", type=int, default=20)
    parser.add_argument(
        "--split-mode",
        choices=["year", "grouped-random"],
        default="grouped-random",
        help="Use fixed validation/test years or a random split that keeps groups together.",
    )
    parser.add_argument(
        "--split-group-by",
        choices=["sample_date", "sample_date_location"],
        default="sample_date",
        help="Grouping key for --split-mode grouped-random.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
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
        "--top-shap-features",
        type=int,
        default=10,
        help="Print/save the top N mean absolute SHAP features per target. Use 0 to skip.",
    )
    parser.add_argument("--taxonomy-16s", type=Path, default=DEFAULT_16S_TAXONOMY)
    parser.add_argument("--taxonomy-18s", type=Path, default=DEFAULT_18S_TAXONOMY)
    parser.set_defaults(drop_zero_targets=True)
    return parser.parse_args()


if __name__ == "__main__":
    main()
