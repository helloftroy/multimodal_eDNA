#!/usr/bin/env python3
"""Apply Stage 1 Granite ecology regressors to fish tile manifests.

This creates an enriched fish manifest with predicted ecology covariates:
  ecology_pred_<target>

The enriched manifest can then be passed to train_granite_fish_bins.py with
--ecology-fusion-mode metadata or --ecology-fusion-mode separate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    from train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder, metadata_vector, pool_encoder_outputs, read_manifest_rows
except ModuleNotFoundError:
    from fish.train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder, metadata_vector, pool_encoder_outputs, read_manifest_rows


def main() -> None:
    args = parse_args()
    rows = read_manifest_rows(args.manifest_csv)
    rows = resolve_tile_paths(rows, args.replace_path_prefix)
    if args.require_tiles:
        rows = [row for row in rows if Path(row["tile_path"]).exists()]
    if not rows:
        raise SystemExit("No usable fish manifest rows.")

    config = read_json(args.stage1_run_dir / "config.json")
    feature_names = read_feature_names(args.stage1_run_dir / "feature_names.txt")
    selection_rows = ecology_selection_rows(args.stage1_run_dir / "summary.csv", args)
    selected_targets = [row["target"] for row in selection_rows if row["selected"] == "1"]
    if not selected_targets:
        raise SystemExit(f"No Stage 1 ecology targets passed --min-r2 {args.min_r2}.")

    print(f"Fish rows: {len(rows):,}", flush=True)
    print(f"Stage 1 run: {args.stage1_run_dir}", flush=True)
    print(f"R2 selector: {args.r2_metric}_r2 > {args.min_r2}", flush=True)
    print(f"Features included ({len(selected_targets)}): {', '.join(ecology_column(target) for target in selected_targets)}", flush=True)
    dropped_targets = [row["target"] for row in selection_rows if row["selected"] != "1"]
    print(f"Features dropped ({len(dropped_targets)}): {', '.join(ecology_column(target) for target in dropped_targets) if dropped_targets else 'none'}", flush=True)

    feature_matrix = build_stage1_feature_matrix(args, rows, config, feature_names)
    cb = import_catboost()
    for target in selected_targets:
        model_path = args.stage1_run_dir / "models" / f"{target}.cbm"
        if not model_path.exists():
            raise SystemExit(f"Missing Stage 1 model for selected target {target}: {model_path}")
        model = cb.CatBoostRegressor()
        model.load_model(model_path)
        pool = cb.Pool(feature_matrix, feature_names=feature_names)
        preds = np.asarray(model.predict(pool), dtype=np.float32)
        col = ecology_column(target)
        for row, pred in zip(rows, preds):
            row[col] = f"{float(pred):.8g}"

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_csv, rows)
    write_selected_targets(args.out_csv.with_suffix(".selected_ecology_targets.csv"), selected_targets, args.stage1_run_dir / "summary.csv")
    write_csv(args.out_csv.with_suffix(".ecology_feature_selection.csv"), selection_rows)
    print(f"Wrote enriched fish manifest: {args.out_csv}", flush=True)
    print(f"Wrote selected target list: {args.out_csv.with_suffix('.selected_ecology_targets.csv')}", flush=True)
    print(f"Wrote ecology feature selection report: {args.out_csv.with_suffix('.ecology_feature_selection.csv')}", flush=True)


def build_stage1_feature_matrix(args: argparse.Namespace, rows: list[dict[str, str]], config: dict[str, Any], feature_names: list[str]) -> np.ndarray:
    feature_blocks = []
    expected_names = []
    if any(name.startswith("granite_pooled_") for name in feature_names):
        embeddings = load_or_extract_embeddings(args, rows)
        feature_blocks.append(embeddings)
        expected_names.extend([f"granite_pooled_{idx:03d}" for idx in range(embeddings.shape[1])])

    metadata_names = [name for name in feature_names if name.startswith("metadata_")]
    if metadata_names:
        metadata_features = config.get("metadata_features") or []
        metadata_mean = np.asarray(config.get("metadata_mean") or [], dtype=np.float32)
        metadata_std = np.asarray(config.get("metadata_std") or [], dtype=np.float32)
        if len(metadata_features) != len(metadata_names):
            raise SystemExit(
                "Stage 1 metadata feature count does not match feature_names.txt: "
                f"{len(metadata_features)} config features vs {len(metadata_names)} feature names."
            )
        metadata = np.stack([metadata_vector(row, metadata_features, metadata_mean, metadata_std) for row in rows]).astype(np.float32)
        feature_blocks.append(metadata)
        expected_names.extend([f"metadata_{feature}" for feature in metadata_features])

    if expected_names != feature_names:
        raise SystemExit(
            "Reconstructed Stage 1 feature names do not match feature_names.txt. "
            "Use a Stage 1 run generated by train_catboost_granite_edna_ecology.py."
        )
    if not feature_blocks:
        raise SystemExit("No Stage 1 feature blocks could be reconstructed.")
    return np.concatenate(feature_blocks, axis=1).astype(np.float32)


def load_or_extract_embeddings(args: argparse.Namespace, rows: list[dict[str, str]]) -> np.ndarray:
    if args.embeddings_npy and args.embeddings_npy.exists():
        embeddings = np.load(args.embeddings_npy)
        if embeddings.shape[0] != len(rows):
            raise SystemExit(f"Embedding row count {embeddings.shape[0]} does not match fish rows {len(rows)}.")
        print(f"Loaded fish embeddings: {args.embeddings_npy} shape={embeddings.shape}", flush=True)
        return embeddings.astype(np.float32)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Extracting fish Granite pooled embeddings on {device}", flush=True)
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
    np.save(args.out_csv.with_suffix(".granite_pooled_embeddings.npy"), embeddings)
    return embeddings


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        arrays.append(np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value))
    return torch.from_numpy(np.stack(arrays, axis=0))


def ecology_selection_rows(summary_csv: Path, args: argparse.Namespace) -> list[dict[str, str]]:
    rows = read_csv(summary_csv)
    out = []
    for row in rows:
        target = row.get("target", "")
        if not target:
            continue
        if args.target_columns and target not in args.target_columns:
            continue
        score = target_r2(row, args.r2_metric)
        selected = math.isfinite(score) and score > args.min_r2
        out_row = dict(row)
        out_row["ecology_feature"] = ecology_column(target)
        out_row["r2_metric"] = args.r2_metric
        out_row["selection_r2"] = f"{score:.8g}" if math.isfinite(score) else "nan"
        out_row["min_r2"] = f"{args.min_r2:.8g}"
        out_row["selected"] = "1" if selected else "0"
        out.append(out_row)
    return out


def target_r2(row: dict[str, str], metric: str) -> float:
    if metric == "test":
        return parse_float(row.get("test_r2", ""))
    if metric == "val":
        return parse_float(row.get("val_r2", ""))
    values = [parse_float(row.get("test_r2", "")), parse_float(row.get("val_r2", ""))]
    finite = [value for value in values if math.isfinite(value)]
    return max(finite) if finite else math.nan


def write_selected_targets(path: Path, selected_targets: list[str], summary_csv: Path) -> None:
    summary = {row.get("target", ""): row for row in read_csv(summary_csv)}
    out = []
    for target in selected_targets:
        row = dict(summary.get(target, {}))
        row["ecology_feature"] = ecology_column(target)
        out.append(row)
    write_csv(path, out)


def ecology_column(target: str) -> str:
    return f"ecology_pred_{target}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def read_feature_names(path: Path) -> list[str]:
    with path.open() as f:
        return [line.strip() for line in f if line.strip()]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(col for row in rows for col in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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


def parse_float(value: str | None) -> float:
    try:
        return float(value or "nan")
    except ValueError:
        return math.nan


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required to apply Stage 1 ecology models.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--stage1-run-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--min-r2", type=float, default=0.0)
    parser.add_argument("--r2-metric", choices=["test", "val", "best"], default="test")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--embeddings-npy", type=Path)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[])
    parser.add_argument("--require-tiles", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
