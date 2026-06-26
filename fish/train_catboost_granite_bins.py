#!/usr/bin/env python3
"""Train CatBoost classifiers on Granite embeddings for fish abundance bins."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from train_catboost_granite_two_step import (
        build_feature_matrix,
        fit_metadata_transform,
        import_catboost,
        print_metadata_normalization,
        resolve_metadata_features,
        split_indices,
        write_config,
        write_feature_names,
    )
    from train_granite_fish_classifier import auprc, auroc
    from train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder, infer_manifest_target_columns, pool_encoder_outputs, read_manifest_rows
    from train_granite_fish_bins import load_backbone_checkpoint
except ModuleNotFoundError:
    from fish.train_catboost_granite_two_step import (
        build_feature_matrix,
        fit_metadata_transform,
        import_catboost,
        print_metadata_normalization,
        resolve_metadata_features,
        split_indices,
        write_config,
        write_feature_names,
    )
    from fish.train_granite_fish_classifier import auprc, auroc
    from fish.train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder, infer_manifest_target_columns, pool_encoder_outputs, read_manifest_rows
    from fish.train_granite_fish_bins import load_backbone_checkpoint


BIN_NAMES = ("zero", "present", "hotspot")


def main() -> None:
    args = parse_args()
    apply_feature_mode(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest_rows(args.manifest_csv)
    rows = resolve_tile_paths(rows, args.replace_path_prefix)
    if args.require_tiles and args.feature_mode in ("satellite", "all"):
        rows = [row for row in rows if Path(row["tile_path"]).exists()]
    if not rows:
        raise SystemExit("No usable manifest rows.")

    target_columns = args.target_columns or read_target_columns_file(args.target_columns_file) or infer_manifest_target_columns(rows)
    train_idx, val_idx, test_idx = split_indices(len(rows), args.val_fraction, args.test_fraction, args.seed)
    thresholds = compute_hotspot_thresholds(rows, target_columns, train_idx, args.hotspot_quantile)
    if args.save_artifacts:
        write_hotspot_thresholds(args.out_dir / "hotspot_thresholds.csv", target_columns, thresholds, args.hotspot_quantile)
        write_split_bin_prevalence(args.out_dir / "split_bin_prevalence.csv", rows, target_columns, train_idx, val_idx, test_idx, thresholds)

    print(f"Rows: {len(rows):,}", flush=True)
    print(f"Split sizes: train={len(train_idx):,} validation={len(val_idx):,} test={len(test_idx):,}", flush=True)
    print(f"Targets ({len(target_columns)}): {', '.join(target_columns)}", flush=True)
    print(f"Feature mode: {args.feature_mode}", flush=True)

    metadata_features = resolve_metadata_features(args, rows)
    ecology_features = resolve_ecology_features(args, rows)
    if ecology_features:
        metadata_features = list(dict.fromkeys(metadata_features + ecology_features))
    print_ecology_feature_selection(args, ecology_features)
    metadata_transform = fit_metadata_transform(rows, train_idx, metadata_features)
    if metadata_transform["numeric_features"]:
        print_metadata_normalization(
            metadata_transform["numeric_features"],
            metadata_transform["numeric_mean"],
            metadata_transform["numeric_std"],
        )

    embeddings = None
    if args.feature_mode in ("satellite", "all"):
        embeddings = load_or_extract_embeddings(args, rows)
        if args.prepare_embeddings_only:
            print("Prepared embeddings only; exiting before CatBoost training.", flush=True)
            return
    else:
        embeddings = np.empty((len(rows), 0), dtype=np.float32)
    feature_matrix, feature_names = build_feature_matrix(rows, embeddings, metadata_transform)
    if feature_matrix.shape[1] == 0:
        raise SystemExit("No features available. Use --feature-mode satellite, metadata, or all with usable inputs.")
    if args.save_artifacts:
        np.save(args.out_dir / "feature_matrix.npy", feature_matrix.astype(np.float32))
        write_feature_names(args.out_dir / "feature_names.txt", feature_names)

    cb = import_catboost()
    all_metrics: dict[str, Any] = {}
    summary_rows = []
    for target_idx, target in enumerate(target_columns):
        print(f"\n=== CatBoost Granite bin classifier target: {target} ===", flush=True)
        y_bins = target_bins(rows, target, thresholds[target_idx])
        available_idx = available_indices(rows, target)
        target_train_idx = [idx for idx in train_idx if idx in available_idx]
        target_val_idx = [idx for idx in val_idx if idx in available_idx]
        target_test_idx = [idx for idx in test_idx if idx in available_idx]
        if len(target_train_idx) == 0 or len(set(y_bins[target_train_idx])) < 2:
            print(
                f"Skipping target {target}: insufficient available training classes "
                f"(available_train_n={len(target_train_idx)}).",
                flush=True,
            )
            continue
        target_dir = args.out_dir / target
        if args.save_artifacts:
            target_dir.mkdir(parents=True, exist_ok=True)
        model = train_target(cb, feature_matrix, feature_names, y_bins, target_train_idx, target_val_idx, args, target_dir)
        metrics = {
            "available_n": int(len(available_idx)),
            "train_bin_counts": bin_counts(y_bins[target_train_idx]),
            "validation": evaluate_bins(model, cb, feature_matrix, feature_names, y_bins, target_val_idx),
        }
        if target_test_idx:
            metrics["test"] = evaluate_bins(model, cb, feature_matrix, feature_names, y_bins, target_test_idx)
        if args.save_artifacts:
            model.save_model(target_dir / f"{target}_bin_classifier.cbm")
            save_feature_importance(model, feature_names, target_dir / "feature_importance.csv")
            write_predictions(target_dir / "predictions.csv", model, cb, rows, feature_matrix, feature_names, y_bins, target_train_idx, target_val_idx, target_test_idx, target)
        all_metrics[target] = metrics
        summary_rows.append(summary_row(target, metrics))
        print(json.dumps(metrics, indent=2), flush=True)

    if args.save_artifacts:
        with (args.out_dir / "metrics.json").open("w") as f:
            json.dump(all_metrics, f, indent=2)
        write_csv(args.out_dir / "summary.csv", summary_rows)
        write_config(args.out_dir / "config.json", args, target_columns, metadata_features, metadata_transform, feature_names)
    print_summary(summary_rows)
    if args.save_artifacts:
        print(f"\nSaved CatBoost Granite bin run: {args.out_dir}", flush=True)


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
    train_pool = make_pool(cb, x, y_bins, train_idx, feature_names)
    val_pool = make_pool(cb, x, y_bins, val_idx, feature_names)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    return model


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
    if args.backbone_checkpoint is not None:
        print(load_backbone_checkpoint(backbone, args.backbone_checkpoint), flush=True)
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
    if args.save_embeddings_npy:
        args.save_embeddings_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_embeddings_npy, embeddings)
        print(f"Saved embeddings: {args.save_embeddings_npy} shape={embeddings.shape}", flush=True)
    if args.save_artifacts:
        np.save(args.out_dir / "granite_pooled_embeddings.npy", embeddings)
    return embeddings


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        arrays.append(np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value))
    return torch.from_numpy(np.stack(arrays, axis=0))


def evaluate_bins(model, cb, x, feature_names, y_bins, indices) -> dict[str, Any]:
    if not indices:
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
        "presence_auroc": auroc(presence_true, presence_prob),
        "presence_auprc": auprc(presence_true, presence_prob),
        "presence_prevalence": float(presence_true.mean()) if len(presence_true) else math.nan,
        "hotspot_auroc_overall": auroc(hotspot_true, hotspot_prob),
        "hotspot_auprc_overall": auprc(hotspot_true, hotspot_prob),
        "hotspot_prevalence": float(hotspot_true.mean()) if len(hotspot_true) else math.nan,
        "hotspot_auroc_present_only": auroc(hotspot_true[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
        "hotspot_auprc_present_only": auprc(hotspot_true[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
        "hotspot_prevalence_present_only": float(hotspot_true[present_mask].mean()) if present_mask.any() else math.nan,
        "bin_accuracy": float((pred == y).mean()) if len(y) else math.nan,
    }


def expand_probs(classes, probs):
    expanded = np.zeros((probs.shape[0], 3), dtype=np.float32)
    for col_idx, cls in enumerate(classes):
        expanded[:, int(cls)] = probs[:, col_idx]
    return expanded


def make_pool(cb, x, y, indices, feature_names):
    return cb.Pool(x[indices], label=y[indices], feature_names=feature_names)


def read_target_columns_file(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def target_available(row: dict[str, str], target: str) -> bool:
    value = row.get(target)
    if value is None or str(value).strip() == "":
        return False
    try:
        float(value)
    except ValueError:
        return False
    return True


def available_indices(rows: list[dict[str, str]], target: str) -> set[int]:
    return {idx for idx, row in enumerate(rows) if target_available(row, target)}


def target_bins(rows, target, threshold):
    counts = np.array(
        [float(row.get(target, "0") or 0.0) if target_available(row, target) else np.nan for row in rows],
        dtype=np.float32,
    )
    bins = np.full(len(rows), -1, dtype=np.int32)
    bins[counts > 0] = 1
    bins[counts >= threshold] = 2
    bins[counts <= 0] = 0
    return bins


def compute_hotspot_thresholds(rows, target_columns, train_idx, quantile):
    thresholds = []
    for target in target_columns:
        positives = np.array(
            [
                float(rows[int(idx)].get(target, "0") or 0.0)
                for idx in train_idx
                if target_available(rows[int(idx)], target)
            ],
            dtype=np.float32,
        )
        positives = positives[positives > 0]
        thresholds.append(float(np.quantile(positives, quantile)) if len(positives) else 1.0)
    return np.array(thresholds, dtype=np.float32)


def write_hotspot_thresholds(path, target_columns, thresholds, quantile):
    rows = [{"target": target, "positive_count_quantile": quantile, "hotspot_threshold_count": float(threshold)} for target, threshold in zip(target_columns, thresholds)]
    write_csv(path, rows)


def write_split_bin_prevalence(path, rows, target_columns, train_idx, val_idx, test_idx, thresholds):
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for target_idx, target in enumerate(target_columns):
            available = available_indices(rows, target)
            target_indices = [idx for idx in indices if idx in available]
            bins = target_bins(rows, target, thresholds[target_idx])[target_indices]
            out.append(
                {
                    "split": split,
                    "target": target,
                    "n": int(len(target_indices)),
                    "zero_n": int((bins == 0).sum()),
                    "present_n": int((bins > 0).sum()),
                    "hotspot_n": int((bins == 2).sum()),
                    "presence_prevalence": float((bins > 0).mean()) if len(bins) else math.nan,
                    "hotspot_prevalence": float((bins == 2).mean()) if len(bins) else math.nan,
                }
            )
    write_csv(path, out)


def write_predictions(path, model, cb, rows, x, feature_names, y_bins, train_idx, val_idx, test_idx, target):
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        if not indices:
            continue
        pool = make_pool(cb, x, y_bins, indices, feature_names)
        probs = model.predict_proba(pool)
        if probs.shape[1] < 3:
            probs = expand_probs(model.classes_, probs)
        for row_pos, idx in enumerate(indices):
            row = rows[int(idx)]
            presence_prob = float(1.0 - probs[row_pos, 0])
            out.append(
                {
                    "split": split,
                    "target": target,
                    "row_index": int(idx),
                    "fish_event_id": row.get("fish_event_id", ""),
                    "tile_path": row.get("tile_path", ""),
                    "tile_date": row.get("tile_date", ""),
                    "fish_time": row.get("fish_time", ""),
                    "observed_bin": int(y_bins[idx]),
                    "predicted_bin": int(np.argmax(probs[row_pos])),
                    "prob_zero": float(probs[row_pos, 0]),
                    "prob_present_nonhotspot": float(probs[row_pos, 1]),
                    "prob_hotspot": float(probs[row_pos, 2]),
                    "prob_presence": presence_prob,
                    "prob_hotspot_given_present": float(probs[row_pos, 2] / max(presence_prob, 1e-8)),
                }
            )
    write_csv(path, out)


def save_feature_importance(model, feature_names, path):
    importances = model.get_feature_importance()
    rows = sorted(
        ({"feature": feature, "importance": float(importance)} for feature, importance in zip(feature_names, importances)),
        key=lambda row: row["importance"],
        reverse=True,
    )
    write_csv(path, rows)


def summary_row(target, metrics):
    val = metrics.get("validation", {})
    test = metrics.get("test", {})
    return {
        "target": target,
        "available_n": metrics.get("available_n"),
        "train_zero_n": metrics.get("train_bin_counts", {}).get("zero"),
        "train_present_n": metrics.get("train_bin_counts", {}).get("present"),
        "train_hotspot_n": metrics.get("train_bin_counts", {}).get("hotspot"),
        "val_presence_auroc": val.get("presence_auroc"),
        "val_presence_auprc": val.get("presence_auprc"),
        "val_presence_prevalence": val.get("presence_prevalence"),
        "val_hotspot_auprc_present_only": val.get("hotspot_auprc_present_only"),
        "val_hotspot_prevalence_present_only": val.get("hotspot_prevalence_present_only"),
        "val_bin_accuracy": val.get("bin_accuracy"),
        "test_presence_auroc": test.get("presence_auroc"),
        "test_presence_auprc": test.get("presence_auprc"),
        "test_presence_prevalence": test.get("presence_prevalence"),
        "test_hotspot_auprc_present_only": test.get("hotspot_auprc_present_only"),
        "test_hotspot_prevalence_present_only": test.get("hotspot_prevalence_present_only"),
        "test_bin_accuracy": test.get("bin_accuracy"),
    }


def print_summary(rows):
    columns = [
        "target",
        "available_n",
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
    print("\n=== CatBoost Granite Bin Summary ===", flush=True)
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def bin_counts(y):
    return {"zero": int((y == 0).sum()), "present": int((y > 0).sum()), "hotspot": int((y == 2).sum())}


def resolve_tile_paths(rows, replacements):
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        parsed.append(item.split("=", 1))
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


def apply_feature_mode(args):
    args.include_metadata = args.feature_mode in ("metadata", "all")
    if args.include_ecology_features:
        args.include_metadata = True
    if args.feature_mode == "metadata":
        args.require_tiles = False


def resolve_ecology_features(args: argparse.Namespace, rows: list[dict[str, str]]) -> list[str]:
    if not args.include_ecology_features:
        return []
    if args.ecology_features:
        return args.ecology_features
    prefix = args.ecology_feature_prefix
    features = [col for col in rows[0] if col.startswith(prefix)]
    if not features:
        raise SystemExit(f"--include-ecology-features was requested, but no columns start with '{prefix}'.")
    return features


def print_ecology_feature_selection(args: argparse.Namespace, ecology_features: list[str]) -> None:
    if not args.include_ecology_features:
        return
    selection_csv = args.ecology_selection_csv
    if selection_csv is None:
        selection_csv = args.manifest_csv.with_suffix(".ecology_feature_selection.csv")

    print("\n=== Ecology Feature Selection ===", flush=True)
    if selection_csv.exists():
        rows = read_csv(selection_csv)
        included = [row.get("ecology_feature", "") for row in rows if row.get("selected", "") == "1"]
        dropped = [row.get("ecology_feature", "") for row in rows if row.get("selected", "") != "1"]
        included = [feature for feature in included if feature]
        dropped = [feature for feature in dropped if feature]
        metric = rows[0].get("r2_metric", "") if rows else ""
        min_r2 = rows[0].get("min_r2", "") if rows else ""
        if metric or min_r2:
            print(f"R2 selector: {metric}_r2 > {min_r2}", flush=True)
        print(f"Selection report: {selection_csv}", flush=True)
    else:
        included = list(ecology_features)
        dropped = []
        print(f"Selection report: {selection_csv} not found; inferred included features from manifest columns.", flush=True)
    print(f"Features included ({len(included)}): {', '.join(included) if included else 'none'}", flush=True)
    print(f"Features dropped ({len(dropped)}): {', '.join(dropped) if dropped else 'none'}", flush=True)
    missing = [feature for feature in included if feature not in ecology_features]
    extra = [feature for feature in ecology_features if feature not in included]
    if missing:
        print(f"Selection report features missing from manifest/run inputs: {', '.join(missing)}", flush=True)
    if extra:
        print(f"Manifest ecology features not listed as selected in report: {', '.join(extra)}", flush=True)
    print("", flush=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--target-columns-file", type=Path, help="Newline-delimited target list, useful for combined manifests.")
    parser.add_argument("--feature-mode", choices=["satellite", "metadata", "all"], default="all")
    parser.add_argument("--include-metadata", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--metadata-preset", choices=["none", "catboost", "granite", "both"], default="catboost")
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--include-ecology-features", action="store_true", help="Append ecology_pred_* columns from an enriched fish manifest as numeric CatBoost features.")
    parser.add_argument("--ecology-feature-prefix", default="ecology_pred_")
    parser.add_argument("--ecology-features", nargs="+")
    parser.add_argument("--ecology-selection-csv", type=Path, help="Optional Stage 1 feature-selection report written by apply_granite_edna_ecology_to_fish.py.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--backbone-checkpoint", type=Path, help="Optional continued-pretraining checkpoint with backbone_merged_state_dict or backbone_state_dict.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--embeddings-npy", type=Path)
    parser.add_argument("--save-embeddings-npy", type=Path, help="Save extracted Granite embeddings to this .npy path for reuse.")
    parser.add_argument("--prepare-embeddings-only", action="store_true", help="Extract/save embeddings and exit before fitting CatBoost models.")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[])
    parser.add_argument("--require-tiles", action="store_true")
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save-artifacts", action="store_true", help="Write models, CSVs, metrics JSON, feature matrices, and predictions.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
