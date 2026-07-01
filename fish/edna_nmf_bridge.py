#!/usr/bin/env python3
"""Test NMF ecosystem-type bridge features between eDNA and fish rows.

The bridge stage learns to predict Hellinger NMF sample loadings from shared
spatiotemporal features, optionally with Granite embeddings. The fish stage
then tests whether predicted ecosystem features improve fish abundance-bin
classification.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

try:
    from train_catboost_granite_two_step import (
        CATBOOST_METADATA_FEATURES,
        build_feature_matrix as build_catboost_feature_matrix,
        fit_metadata_transform,
        split_indices,
    )
except ModuleNotFoundError:
    from fish.train_catboost_granite_two_step import (
        CATBOOST_METADATA_FEATURES,
        build_feature_matrix as build_catboost_feature_matrix,
        fit_metadata_transform,
        split_indices,
    )


REPO_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = REPO_DIR.parent
EDNA_PROCESSED = PROJECT_DIR / "eDNA_data_sources" / "processed"
EDNA_PROCESSING_DIR = REPO_DIR / "eDNA_processing"
NMF_DIR = (
    EDNA_PROCESSING_DIR
    if (EDNA_PROCESSING_DIR / "16s_hellinger_nmf_k10_scores.csv").exists()
    and (EDNA_PROCESSING_DIR / "16s_replicate_averaged_metadata.csv").exists()
    else EDNA_PROCESSED / "hellinger_nmf_exports"
)
DEFAULT_FISH_MANIFEST = Path("gf_maxn_top10_granite_manifest.csv")
DEFAULT_OUT_DIR = Path("model_runs/edna_nmf_bridge")

GENE_TYPES = ("16S", "18S")
K_VALUES = (5, 10, 15, 20)
TARGET_REPRESENTATIONS = ("soft_assign", "soft_probs", "full_loadings")
BRIDGE_FEATURE_SETS = ("spatio_only", "spatio_granite")
FISH_FEATURE_COMBOS = ("fish_metadata_baseline", "fish_granite_baseline", "edna_only", "spatio_plus_edna", "granite_plus_edna")
LEGACY_FISH_FEATURE_COMBOS = ("baseline",)
BASELINE_FISH_COMBOS = {"fish_metadata_baseline", "fish_granite_baseline", "baseline"}
EMBEDDING_DIM = 512
GEAR_COLUMN = "gear"

NON_TARGET_COLUMNS = {
    "",
    "row_index",
    "source_dataset",
    "fish_event_id",
    "fish_time",
    "fish_date",
    "fish_year",
    "fish_month",
    "fish_dayofyear",
    "fish_lat",
    "fish_lon",
    "tile_path",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "match_day_gap",
    "match_distance_km",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "gear",
    "region",
    "sub_region",
}
NON_SPECIES_TARGET_NAMES = {
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
}


@dataclass(frozen=True)
class BridgeArtifacts:
    model_dir: Path
    bridge_val_metric: float
    bridge_metric_name: str
    detail_values: list[float]
    detail_names: list[str]
    train_n: int
    val_n: int
    predicted_fish_ecology: pd.DataFrame
    redundant_flag: bool
    redundant_components: list[str]


def main() -> None:
    args = parse_args()
    if args.fish_target_report_csv is None:
        args.fish_target_report_csv = args.out_dir / "fish_target_report.csv"
    if args.fish_split_report_csv is None:
        args.fish_split_report_csv = args.out_dir / "fish_split_bin_prevalence.csv"
    if args.bridge_summary_csv is None:
        args.bridge_summary_csv = args.out_dir / "edna_nmf_bridge_quality_summary.csv"
    if args.target_metrics_csv is None:
        args.target_metrics_csv = args.out_dir / "edna_nmf_bridge_target_metrics.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bridge_root = args.out_dir / "bridge_models"
    bridge_root.mkdir(parents=True, exist_ok=True)

    fish_df, fish_embeddings = load_fish_rows(args)
    target_columns = resolve_fish_targets(fish_df, args)
    if not target_columns:
        raise SystemExit("No fish target columns were found. Pass --fish-target-columns or --fish-target-columns-file.")
    target_report = fish_target_report(fish_df, target_columns, args)
    target_report.to_csv(args.fish_target_report_csv, index=False)
    fish_rows = dataframe_to_rows(fish_df)
    train_idx, val_idx, test_idx = split_indices(len(fish_rows), args.val_fraction, args.test_fraction, args.seed)
    split_report = fish_split_bin_prevalence(fish_df, target_columns, train_idx, val_idx, test_idx, args.hotspot_quantile)
    split_report.to_csv(args.fish_split_report_csv, index=False)
    print(f"Fish rows: {len(fish_df):,}", flush=True)
    print(f"Fish split sizes: train={len(train_idx):,} validation={len(val_idx):,} test={len(test_idx):,}", flush=True)
    print(f"Fish targets ({len(target_columns)}): {', '.join(target_columns)}", flush=True)
    print(f"Fish target report: {args.fish_target_report_csv}", flush=True)
    print(f"Fish split report: {args.fish_split_report_csv}", flush=True)
    if args.target_probe_only:
        print("Target probe only requested; exiting before eDNA bridge/fish model training.", flush=True)
        return

    cb = import_catboost()
    grid = experiment_grid(args)
    result_rows: list[dict[str, Any]] = []
    target_metric_rows: list[dict[str, Any]] = []
    bridge_summary_rows: list[dict[str, Any]] = []
    baseline_combos = [combo for combo in fish_combos_for_args(args) if combo in BASELINE_FISH_COMBOS]
    for baseline_combo in baseline_combos:
        print(f"Running {baseline_combo} once; it does not depend on eDNA bridge settings.", flush=True)
        baseline_bridge = empty_bridge_artifacts()
        rows, target_rows = run_fish_cv(
            cb=cb,
            fish_df=fish_df,
            fish_rows=fish_rows,
            fish_embeddings=fish_embeddings,
            predicted_ecology=pd.DataFrame(index=fish_df.index),
            target_columns=target_columns,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            gene_type="none",
            k=0,
            target_representation="none",
            bridge_feature_set="none",
            fish_combo=baseline_combo,
            bridge=baseline_bridge,
            args=args,
        )
        result_rows.append(rows)
        target_metric_rows.extend(target_rows)
        write_results(args.results_csv, result_rows)
        write_union_csv(args.target_metrics_csv, target_metric_rows)

    for gene_type, k, target_representation, bridge_feature_set in grid:
        nmf_scores = load_nmf_scores(gene_type, k, args.nmf_dir)
        edna_metadata = load_edna_metadata(gene_type, args.nmf_dir)
        edna_df = join_edna_scores_metadata(nmf_scores, edna_metadata)
        edna_df, edna_embeddings = load_edna_embeddings(args, gene_type, k, edna_df)
        bridge_features = build_feature_frame(edna_df, edna_embeddings, bridge_feature_set, label="eDNA")
        fish_bridge_features = build_feature_frame(fish_df, fish_embeddings, bridge_feature_set, label="fish")
        targets = make_bridge_targets(edna_df, k, target_representation)

        bridge_id = f"{gene_type}_K{k}_{target_representation}_{bridge_feature_set}"
        bridge_dir = bridge_root / bridge_id
        bridge_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Training bridge: gene_type={gene_type} K={k} "
            f"target={target_representation} bridge_features={bridge_feature_set}",
            flush=True,
        )
        bridge = train_bridge_models(
            cb,
            bridge_features,
            targets,
            target_representation,
            bridge_dir,
            args,
        )
        predicted_ecology = predict_bridge_on_fish(cb, bridge_dir, fish_bridge_features, target_representation, k)
        diagnostics = bridge_diagnostics(predicted_ecology, fish_df)
        bridge = BridgeArtifacts(
            model_dir=bridge.model_dir,
            bridge_val_metric=bridge.bridge_val_metric,
            bridge_metric_name=bridge.bridge_metric_name,
            detail_values=bridge.detail_values,
            detail_names=bridge.detail_names,
            train_n=bridge.train_n,
            val_n=bridge.val_n,
            predicted_fish_ecology=predicted_ecology,
            redundant_flag=diagnostics["redundant_flag"],
            redundant_components=diagnostics["redundant_components"],
        )
        diagnostics["correlations"].to_csv(bridge_dir / "fish_predicted_ecology_spearman.csv", index=False)
        predicted_ecology.to_csv(bridge_dir / "fish_predicted_ecosystem_features.csv", index=False)
        bridge_summary_rows.append(
            bridge_summary_row(
                gene_type=gene_type,
                k=k,
                target_representation=target_representation,
                bridge_feature_set=bridge_feature_set,
                bridge_features=bridge_features,
                bridge=bridge,
            )
        )
        write_union_csv(args.bridge_summary_csv, bridge_summary_rows)

        for fish_combo in fish_combos_for_args(args):
            if fish_combo in BASELINE_FISH_COMBOS:
                continue
            rows, target_rows = run_fish_cv(
                cb=cb,
                fish_df=fish_df,
                fish_rows=fish_rows,
                fish_embeddings=fish_embeddings,
                predicted_ecology=bridge.predicted_fish_ecology,
                target_columns=target_columns,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                gene_type=gene_type,
                k=k,
                target_representation=target_representation,
                bridge_feature_set=bridge_feature_set,
                fish_combo=fish_combo,
                bridge=bridge,
                args=args,
            )
            result_rows.append(rows)
            target_metric_rows.extend(target_rows)
            write_results(args.results_csv, result_rows)
            write_union_csv(args.target_metrics_csv, target_metric_rows)

    write_results(args.results_csv, result_rows)
    write_union_csv(args.target_metrics_csv, target_metric_rows)
    write_union_csv(args.bridge_summary_csv, bridge_summary_rows)
    print_top_configs(result_rows, args.top_n)
    print(f"\nWrote results: {args.results_csv}", flush=True)
    print(f"Wrote per-target fish metrics: {args.target_metrics_csv}", flush=True)
    print(f"Wrote bridge quality summary: {args.bridge_summary_csv}", flush=True)


def experiment_grid(args: argparse.Namespace) -> list[tuple[str, int, str, str]]:
    if args.dry_run:
        return [("16S", 10, "soft_probs", "spatio_granite")]
    return [
        (gene_type, k, target, features)
        for gene_type in args.gene_types
        for k in args.k_values
        for target in args.target_representations
        for features in args.bridge_feature_sets
    ]


def fish_combos_for_args(args: argparse.Namespace) -> list[str]:
    combos = []
    for combo in args.fish_feature_combos:
        normalized = "fish_granite_baseline" if combo == "baseline" else combo
        if normalized not in combos:
            combos.append(normalized)
    return combos


def empty_bridge_artifacts() -> BridgeArtifacts:
    return BridgeArtifacts(
        model_dir=Path("."),
        bridge_val_metric=math.nan,
        bridge_metric_name="none",
        detail_values=[],
        detail_names=[],
        train_n=0,
        val_n=0,
        predicted_fish_ecology=pd.DataFrame(),
        redundant_flag=False,
        redundant_components=[],
    )


def load_nmf_scores(gene_type: str, k: int, nmf_dir: Path) -> pd.DataFrame:
    path = nmf_dir / f"{gene_type.lower()}_hellinger_nmf_k{k}_scores.csv"
    if not path.exists():
        raise SystemExit(f"Missing NMF scores: {path}")
    return pd.read_csv(path)


def load_edna_metadata(gene_type: str, nmf_dir: Path) -> pd.DataFrame:
    path = nmf_dir / f"{gene_type.lower()}_replicate_averaged_metadata.csv"
    if not path.exists():
        raise SystemExit(f"Missing NMF metadata: {path}")
    return pd.read_csv(path)


def join_edna_scores_metadata(scores: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if "group_id" not in scores.columns or "group_id" not in metadata.columns:
        raise SystemExit("NMF scores and metadata must both contain group_id.")
    merged = metadata.merge(scores, on="group_id", how="inner", suffixes=("", "_score"))
    if merged.empty:
        raise SystemExit("No eDNA rows after joining NMF scores to metadata.")
    return merged


def load_edna_embeddings(args: argparse.Namespace, gene_type: str, k: int, edna_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray | None]:
    if args.edna_embeddings_npy:
        path = Path(str(args.edna_embeddings_npy).format(gene_type=gene_type.lower(), K=k, k=k))
        embeddings = np.load(path)
        if args.edna_embedding_manifest_csv:
            manifest_path = Path(str(args.edna_embedding_manifest_csv).format(gene_type=gene_type.lower(), K=k, k=k))
            manifest = pd.read_csv(manifest_path)
            if len(manifest) != embeddings.shape[0]:
                raise SystemExit(
                    f"eDNA embedding manifest rows {len(manifest)} do not match embedding rows {embeddings.shape[0]}: "
                    f"{manifest_path} / {path}"
                )
            if "group_id" not in manifest.columns:
                raise SystemExit(f"eDNA embedding manifest must contain group_id for alignment: {manifest_path}")
            keep = pd.DataFrame({"group_id": manifest["group_id"].astype(str), "_embedding_row": np.arange(len(manifest))})
            aligned = edna_df.copy()
            aligned["group_id"] = aligned["group_id"].astype(str)
            aligned = aligned.merge(keep, on="group_id", how="inner")
            if aligned.empty:
                raise SystemExit(f"No eDNA NMF rows matched embedding manifest by group_id: {manifest_path}")
            row_idx = aligned.pop("_embedding_row").to_numpy(dtype=int)
            print(
                f"Aligned eDNA embeddings by group_id: kept {len(aligned):,}/{len(edna_df):,} NMF rows "
                f"from {manifest_path}",
                flush=True,
            )
            return aligned.reset_index(drop=True), embeddings[row_idx].astype(np.float32)
        validate_embedding_rows(path, embeddings, len(edna_df))
        return edna_df, embeddings.astype(np.float32)
    return edna_df, None


def load_fish_rows(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray | None]:
    if args.fish_bundle:
        return load_fish_bundle(args.fish_bundle)
    if not args.fish_csv.exists():
        raise SystemExit(f"Missing fish CSV/manifest: {args.fish_csv}")
    fish_df = pd.read_csv(args.fish_csv)
    embeddings = None
    if args.fish_embeddings_npy:
        embeddings = np.load(args.fish_embeddings_npy).astype(np.float32)
        validate_embedding_rows(args.fish_embeddings_npy, embeddings, len(fish_df))
    else:
        emb_cols = embedding_columns(fish_df)
        if emb_cols:
            embeddings = fish_df[emb_cols].to_numpy(dtype=np.float32)
    return fish_df, embeddings


def load_fish_bundle(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    if not path.exists():
        raise SystemExit(f"Missing fish embedding bundle: {path}")
    with zipfile.ZipFile(path) as zf:
        with zf.open("metadata.csv") as f:
            fish_df = pd.read_csv(f)
        with zf.open("embeddings.npy") as f:
            data = io.BytesIO(f.read())
            embeddings = np.load(data).astype(np.float32)
    validate_embedding_rows(path, embeddings, len(fish_df))
    return fish_df, embeddings


def validate_embedding_rows(path: Path, embeddings: np.ndarray, n_rows: int) -> None:
    if embeddings.ndim != 2:
        raise SystemExit(f"Embeddings must be 2D: {path} shape={embeddings.shape}")
    if embeddings.shape[0] != n_rows:
        raise SystemExit(f"Embedding row count {embeddings.shape[0]} does not match table rows {n_rows}: {path}")


def embedding_columns(df: pd.DataFrame) -> list[str]:
    emb_cols = [f"emb_{idx}" for idx in range(EMBEDDING_DIM)]
    if all(col in df.columns for col in emb_cols):
        return emb_cols
    granite_cols = [f"granite_pooled_{idx:03d}" for idx in range(EMBEDDING_DIM)]
    if all(col in df.columns for col in granite_cols):
        return granite_cols
    return []


def make_bridge_targets(edna_df: pd.DataFrame, k: int, target_representation: str) -> np.ndarray:
    cols = [f"NMF{i}" for i in range(1, k + 1)]
    missing = [col for col in cols if col not in edna_df.columns]
    if missing:
        raise SystemExit(f"Missing NMF target columns: {', '.join(missing)}")
    loadings = edna_df[cols].to_numpy(dtype=np.float32)
    if target_representation == "full_loadings":
        return loadings
    row_sums = loadings.sum(axis=1, keepdims=True)
    probs = np.divide(loadings, row_sums, out=np.zeros_like(loadings), where=row_sums > 0)
    if target_representation == "soft_probs":
        return probs
    if target_representation == "soft_assign":
        return np.argmax(probs, axis=1).astype(np.int32)
    raise ValueError(target_representation)


def build_feature_frame(
    df: pd.DataFrame,
    embeddings: np.ndarray | None,
    feature_set: str,
    label: str,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    lat = resolve_numeric_series(df, ["fish_lat", "edna_lat", "lat", "tile_lat", "latitude"])
    lon = resolve_numeric_series(df, ["fish_lon", "edna_lon", "lon", "tile_lon", "longitude"])
    day = resolve_dayofyear(df)
    depth = resolve_numeric_series(df, ["ocean_depth_m", "sample_depth_m", "minimumDepthInMeters", "depth_m", "depth"])
    out["lat_sin_f1"] = np.sin(np.deg2rad(lat))
    out["lat_cos_f1"] = np.cos(np.deg2rad(lat))
    out["lat_sin_f2"] = np.sin(np.deg2rad(2.0 * lat))
    out["lat_cos_f2"] = np.cos(np.deg2rad(2.0 * lat))
    out["lat_sin_f4"] = np.sin(np.deg2rad(4.0 * lat))
    out["lat_cos_f4"] = np.cos(np.deg2rad(4.0 * lat))
    out["lon_sin_f1"] = np.sin(np.deg2rad(lon))
    out["lon_cos_f1"] = np.cos(np.deg2rad(lon))
    out["lon_sin_f2"] = np.sin(np.deg2rad(2.0 * lon))
    out["lon_cos_f2"] = np.cos(np.deg2rad(2.0 * lon))
    out["lon_sin_f4"] = np.sin(np.deg2rad(4.0 * lon))
    out["lon_cos_f4"] = np.cos(np.deg2rad(4.0 * lon))
    out["dayofyear_sin"] = np.sin(2.0 * math.pi * (day - 1.0) / 365.25)
    out["dayofyear_cos"] = np.cos(2.0 * math.pi * (day - 1.0) / 365.25)
    out["depth_m"] = depth
    out[GEAR_COLUMN] = resolve_categorical_series(df, ["gear", "Gear", "GEAR"]).fillna("NA").astype(str)

    if feature_set == "spatio_granite":
        if embeddings is None:
            raise SystemExit(f"{label} feature_set=spatio_granite requires embeddings. Provide embedding columns or a .npy/bundle.")
        for idx in range(embeddings.shape[1]):
            out[f"emb_{idx}"] = embeddings[:, idx]
    elif feature_set != "spatio_only":
        raise ValueError(feature_set)
    return out


def resolve_numeric_series(df: pd.DataFrame, candidates: list[str]) -> np.ndarray:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return np.zeros(len(df), dtype=np.float32)


def resolve_categorical_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return pd.Series(["NA"] * len(df), index=df.index)


def resolve_dayofyear(df: pd.DataFrame) -> np.ndarray:
    for col in ["fish_dayofyear", "tile_dayofyear", "dayofyear"]:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return values.fillna(values.median()).to_numpy(dtype=np.float32)
    for col in ["fish_time", "edna_time", "eventDateZulu", "tile_date", "date"]:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
            if parsed.notna().any():
                doy = parsed.dt.dayofyear.astype(float)
                return doy.fillna(doy.median()).to_numpy(dtype=np.float32)
    return np.ones(len(df), dtype=np.float32)


def train_bridge_models(
    cb,
    features: pd.DataFrame,
    targets: np.ndarray,
    target_representation: str,
    model_dir: Path,
    args: argparse.Namespace,
) -> BridgeArtifacts:
    cat_features = cat_feature_names(features)
    feature_names = list(features.columns)
    if target_representation == "soft_assign":
        labels = targets.astype(np.int32)
        train_idx, val_idx = stratified_train_val_indices(labels, args.seed, args.bridge_val_fraction)
        model = cb.CatBoostClassifier(
            iterations=args.iterations,
            learning_rate=args.learning_rate,
            depth=args.depth,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=args.seed,
            od_type="Iter",
            od_wait=args.early_stopping_rounds,
            verbose=args.verbose_every,
            allow_writing_files=False,
        )
        train_pool = cb.Pool(features.iloc[train_idx], label=labels[train_idx], cat_features=cat_features, feature_names=feature_names)
        val_pool = cb.Pool(features.iloc[val_idx], label=labels[val_idx], cat_features=cat_features, feature_names=feature_names)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        pred = model.predict(val_pool).astype(int).reshape(-1)
        classes = sorted(np.unique(labels).tolist())
        per_class = f1_score(labels[val_idx], pred, average=None, labels=classes, zero_division=0).astype(float).tolist()
        metric = float(f1_score(labels[val_idx], pred, average="macro", zero_division=0))
        model.save_model(model_dir / "soft_assign_multiclass.cbm")
        write_json(model_dir / "bridge_metrics.json", {"macro_f1": metric, "per_class_f1": per_class, "classes": classes})
        write_feature_names(model_dir / "feature_names.txt", feature_names)
        return BridgeArtifacts(
            model_dir=model_dir,
            bridge_val_metric=metric,
            bridge_metric_name="macro_f1",
            detail_values=per_class,
            detail_names=[f"class_{cls}_f1" for cls in classes],
            train_n=int(len(train_idx)),
            val_n=int(len(val_idx)),
            predicted_fish_ecology=pd.DataFrame(),
            redundant_flag=False,
            redundant_components=[],
        )

    train_idx, val_idx = random_train_val_indices(len(features), args.seed, args.bridge_val_fraction)
    r2_values = []
    for component_idx in range(targets.shape[1]):
        target_name = f"NMF{component_idx + 1}"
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
            allow_writing_files=False,
        )
        train_pool = cb.Pool(features.iloc[train_idx], label=targets[train_idx, component_idx], cat_features=cat_features, feature_names=feature_names)
        val_pool = cb.Pool(features.iloc[val_idx], label=targets[val_idx, component_idx], cat_features=cat_features, feature_names=feature_names)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        pred = model.predict(val_pool)
        r2_values.append(r2_score(targets[val_idx, component_idx], pred))
        model.save_model(model_dir / f"{target_name}_regressor.cbm")
    metric = float(np.nanmean(r2_values))
    write_json(model_dir / "bridge_metrics.json", {"mean_r2": metric, "per_component_r2": r2_values})
    write_feature_names(model_dir / "feature_names.txt", feature_names)
    return BridgeArtifacts(
        model_dir=model_dir,
        bridge_val_metric=metric,
        bridge_metric_name="mean_component_r2",
        detail_values=r2_values,
        detail_names=[f"NMF{idx + 1}_r2" for idx in range(len(r2_values))],
        train_n=int(len(train_idx)),
        val_n=int(len(val_idx)),
        predicted_fish_ecology=pd.DataFrame(),
        redundant_flag=False,
        redundant_components=[],
    )


def predict_bridge_on_fish(cb, model_dir: Path, fish_features: pd.DataFrame, target_representation: str, k: int) -> pd.DataFrame:
    feature_names = read_feature_names(model_dir / "feature_names.txt")
    fish_features = fish_features.reindex(columns=feature_names, fill_value=0)
    cat_features = cat_feature_names(fish_features)
    if target_representation == "soft_assign":
        model = cb.CatBoostClassifier()
        model.load_model(model_dir / "soft_assign_multiclass.cbm")
        pool = cb.Pool(fish_features, cat_features=cat_features, feature_names=feature_names)
        probs_raw = model.predict_proba(pool)
        probs = np.zeros((len(fish_features), k), dtype=np.float32)
        for col_idx, cls in enumerate(model.classes_):
            probs[:, int(cls)] = probs_raw[:, col_idx]
        return pd.DataFrame(probs, columns=[f"edna_nmf_{i + 1}" for i in range(k)])

    preds = []
    pool = cb.Pool(fish_features, cat_features=cat_features, feature_names=feature_names)
    for component_idx in range(k):
        model = cb.CatBoostRegressor()
        model.load_model(model_dir / f"NMF{component_idx + 1}_regressor.cbm")
        preds.append(model.predict(pool))
    matrix = np.stack(preds, axis=1).astype(np.float32)
    return pd.DataFrame(matrix, columns=[f"edna_nmf_{i + 1}" for i in range(k)])


def bridge_diagnostics(predicted_ecology: pd.DataFrame, fish_df: pd.DataFrame) -> dict[str, Any]:
    metadata = {
        "lat": resolve_numeric_series(fish_df, ["fish_lat", "lat", "tile_lat"]),
        "lon": resolve_numeric_series(fish_df, ["fish_lon", "lon", "tile_lon"]),
        "dayofyear": resolve_dayofyear(fish_df),
        "depth": resolve_numeric_series(fish_df, ["ocean_depth_m", "depth_m", "minimumDepthInMeters", "depth"]),
    }
    rows = []
    redundant = []
    for component in predicted_ecology.columns:
        max_abs = 0.0
        for variable, values in metadata.items():
            r, p = spearman(predicted_ecology[component].to_numpy(dtype=np.float32), values)
            max_abs = max(max_abs, abs(r) if math.isfinite(r) else 0.0)
            rows.append({"component": component, "variable": variable, "spearman_r": r, "p_value": p})
        if max_abs > 0.7:
            redundant.append(component)
    return {
        "correlations": pd.DataFrame(rows),
        "redundant_flag": bool(redundant),
        "redundant_components": redundant,
    }


def run_fish_cv(
    cb,
    fish_df: pd.DataFrame,
    fish_rows: list[dict[str, str]],
    fish_embeddings: np.ndarray | None,
    predicted_ecology: pd.DataFrame,
    target_columns: list[str],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    gene_type: str,
    k: int,
    target_representation: str,
    bridge_feature_set: str,
    fish_combo: str,
    bridge: BridgeArtifacts,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fish_features = build_fish_feature_combo(fish_rows, fish_embeddings, predicted_ecology, fish_combo, train_idx)
    fold_metrics = []
    target_metric_rows = []
    for target in target_columns:
        y_counts = target_values(fish_df, target)
        available = np.isfinite(y_counts)
        if available.sum() < args.min_fish_rows:
            continue
        available_idx = np.flatnonzero(available)
        available_set = set(int(idx) for idx in available_idx)
        target_train_idx = [idx for idx in train_idx if idx in available_set]
        target_val_idx = [idx for idx in val_idx if idx in available_set]
        target_test_idx = [idx for idx in test_idx if idx in available_set]
        if len(target_train_idx) == 0:
            continue
        threshold = hotspot_threshold(y_counts[np.asarray(target_train_idx, dtype=int)], args.hotspot_quantile)
        y_bins = abundance_bins(y_counts, threshold)
        train_labels = y_bins[np.asarray(target_train_idx, dtype=int)]
        if len(np.unique(train_labels[train_labels >= 0])) < 2:
            continue
        print(
            f"Running: gene_type={gene_type} K={k} target={target_representation} "
            f"bridge_features={bridge_feature_set} fish_combo={fish_combo} target={target}",
            flush=True,
        )
        metrics = fit_evaluate_fish_split(cb, fish_features, y_bins, target_train_idx, target_val_idx, target_test_idx, args)
        if metrics:
            metrics["target"] = target
            metrics["display_target"] = display_target_name(target)
            metrics["hotspot_threshold"] = threshold
            fold_metrics.append(metrics)
            target_metric_rows.append(
                fish_target_metric_row(
                    gene_type=gene_type,
                    k=k,
                    target_representation=target_representation,
                    bridge_feature_set=bridge_feature_set,
                    fish_combo=fish_combo,
                    bridge=bridge,
                    metrics=metrics,
                )
            )
    summary = summarize_fish_experiment(
        gene_type,
        k,
        target_representation,
        bridge_feature_set,
        fish_combo,
        bridge,
        fold_metrics,
        target_columns,
    )
    return summary, target_metric_rows


def build_fish_feature_combo(
    fish_rows: list[dict[str, str]],
    fish_embeddings: np.ndarray | None,
    predicted_ecology: pd.DataFrame,
    fish_combo: str,
    train_idx: list[int],
) -> pd.DataFrame:
    metadata = build_catboost_metadata_frame(fish_rows, train_idx)
    if fish_combo == "fish_metadata_baseline":
        return metadata
    if fish_combo in {"fish_granite_baseline", "baseline"}:
        if fish_embeddings is None:
            raise SystemExit("fish_combo=fish_granite_baseline requires fish embeddings.")
        return append_embeddings(metadata, fish_embeddings)
    if fish_combo == "edna_only":
        return predicted_ecology.reset_index(drop=True)
    if fish_combo == "spatio_plus_edna":
        return pd.concat([metadata.reset_index(drop=True), predicted_ecology.reset_index(drop=True)], axis=1)
    if fish_combo == "granite_plus_edna":
        if fish_embeddings is None:
            raise SystemExit("fish_combo=granite_plus_edna requires fish embeddings.")
        return pd.concat([append_embeddings(metadata, fish_embeddings).reset_index(drop=True), predicted_ecology.reset_index(drop=True)], axis=1)
    raise ValueError(fish_combo)


def build_catboost_metadata_frame(fish_rows: list[dict[str, str]], train_idx: list[int]) -> pd.DataFrame:
    transform = fit_metadata_transform(fish_rows, train_idx, list(CATBOOST_METADATA_FEATURES))
    empty_embeddings = np.empty((len(fish_rows), 0), dtype=np.float32)
    matrix, names = build_catboost_feature_matrix(fish_rows, empty_embeddings, transform)
    return pd.DataFrame(matrix, columns=names)


def append_embeddings(features: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    emb = pd.DataFrame(embeddings, columns=[f"emb_{idx}" for idx in range(embeddings.shape[1])])
    return pd.concat([features.reset_index(drop=True), emb], axis=1)


def fit_evaluate_fish_split(
    cb,
    features: pd.DataFrame,
    y_bins: np.ndarray,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    args: argparse.Namespace,
) -> dict[str, float]:
    cat_features = cat_feature_names(features)
    feature_names = list(features.columns)
    train_idx = [idx for idx in train_idx if y_bins[idx] >= 0]
    val_idx = [idx for idx in val_idx if y_bins[idx] >= 0]
    test_idx = [idx for idx in test_idx if y_bins[idx] >= 0]
    if len(train_idx) == 0 or len(val_idx) == 0 or len(np.unique(y_bins[train_idx])) < 2:
        return {}
    model = cb.CatBoostClassifier(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="MultiClass",
        eval_metric="MultiClass",
        random_seed=args.seed,
        od_type="Iter",
        od_wait=args.early_stopping_rounds,
        verbose=args.verbose_every,
        allow_writing_files=False,
    )
    train_pool = cb.Pool(features.iloc[train_idx], label=y_bins[train_idx], cat_features=cat_features, feature_names=feature_names)
    val_pool = cb.Pool(features.iloc[val_idx], label=y_bins[val_idx], cat_features=cat_features, feature_names=feature_names)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    metrics = prefixed_bin_metrics("val", evaluate_fish_indices(model, cb, features, feature_names, y_bins, val_idx))
    metrics.update(prefixed_bin_metrics("test", evaluate_fish_indices(model, cb, features, feature_names, y_bins, test_idx)))
    return metrics


def evaluate_fish_indices(model, cb, features: pd.DataFrame, feature_names: list[str], y_bins: np.ndarray, indices: list[int]) -> dict[str, float]:
    if not indices:
        return {
            "presence_auroc": math.nan,
            "presence_auprc": math.nan,
            "hotspot_auprc": math.nan,
            "bin_accuracy": math.nan,
        }
    pool = cb.Pool(features.iloc[indices], label=y_bins[indices], cat_features=cat_feature_names(features), feature_names=feature_names)
    probs = model.predict_proba(pool)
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
        "presence_auroc": binary_auroc(presence_true, presence_prob),
        "presence_auprc": binary_auprc(presence_true, presence_prob),
        "hotspot_auprc": binary_auprc(hotspot_true[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
        "bin_accuracy": float(accuracy_score(y, pred)),
    }


def prefixed_bin_metrics(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def summarize_fish_experiment(
    gene_type: str,
    k: int,
    target_representation: str,
    bridge_feature_set: str,
    fish_combo: str,
    bridge: BridgeArtifacts,
    fold_metrics: list[dict[str, float]],
    requested_targets: list[str],
) -> dict[str, Any]:
    evaluated_targets = sorted({row["target"] for row in fold_metrics}) if fold_metrics else []
    return {
        "gene_type": gene_type,
        "K": k,
        "target_representation": target_representation,
        "bridge_feature_set": bridge_feature_set,
        "bridge_feature_description": describe_bridge_features(bridge_feature_set),
        "fish_feature_combo": fish_combo,
        "fish_feature_description": describe_fish_features(fish_combo),
        "fish_requested_target_count": len(requested_targets),
        "fish_target_count": len(evaluated_targets),
        "fish_model_target_count": len(fold_metrics),
        "fish_evaluated_targets": ",".join(evaluated_targets),
        "val_presence_auroc": mean_metric(fold_metrics, "val_presence_auroc"),
        "val_presence_auprc": mean_metric(fold_metrics, "val_presence_auprc"),
        "val_hotspot_auprc_present_only": mean_metric(fold_metrics, "val_hotspot_auprc"),
        "val_bin_accuracy": mean_metric(fold_metrics, "val_bin_accuracy"),
        "val_presence_auroc_std_by_target": std_metric(fold_metrics, "val_presence_auroc"),
        "val_presence_auprc_std_by_target": std_metric(fold_metrics, "val_presence_auprc"),
        "val_hotspot_auprc_present_only_std_by_target": std_metric(fold_metrics, "val_hotspot_auprc"),
        "val_bin_accuracy_std_by_target": std_metric(fold_metrics, "val_bin_accuracy"),
        "test_presence_auroc": mean_metric(fold_metrics, "test_presence_auroc"),
        "test_presence_auprc": mean_metric(fold_metrics, "test_presence_auprc"),
        "test_hotspot_auprc_present_only": mean_metric(fold_metrics, "test_hotspot_auprc"),
        "test_bin_accuracy": mean_metric(fold_metrics, "test_bin_accuracy"),
        "test_presence_auroc_std_by_target": std_metric(fold_metrics, "test_presence_auroc"),
        "test_presence_auprc_std_by_target": std_metric(fold_metrics, "test_presence_auprc"),
        "test_hotspot_auprc_present_only_std_by_target": std_metric(fold_metrics, "test_hotspot_auprc"),
        "test_bin_accuracy_std_by_target": std_metric(fold_metrics, "test_bin_accuracy"),
        "bridge_val_metric": bridge.bridge_val_metric,
        "bridge_detail_values": json.dumps(bridge.detail_values),
        "potentially_redundant_with_metadata": int(bridge.redundant_flag),
        "redundant_components": ",".join(bridge.redundant_components),
    }


def fish_target_metric_row(
    gene_type: str,
    k: int,
    target_representation: str,
    bridge_feature_set: str,
    fish_combo: str,
    bridge: BridgeArtifacts,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "gene_type": gene_type,
        "K": k,
        "target_representation": target_representation,
        "bridge_feature_set": bridge_feature_set,
        "bridge_feature_description": describe_bridge_features(bridge_feature_set),
        "fish_feature_combo": fish_combo,
        "fish_feature_description": describe_fish_features(fish_combo),
        "target": metrics.get("target", ""),
        "display_target": metrics.get("display_target", display_target_name(str(metrics.get("target", "")))),
        "hotspot_threshold": metrics.get("hotspot_threshold", math.nan),
        "val_presence_auroc": metrics.get("val_presence_auroc", math.nan),
        "val_presence_auprc": metrics.get("val_presence_auprc", math.nan),
        "val_hotspot_auprc_present_only": metrics.get("val_hotspot_auprc", math.nan),
        "val_bin_accuracy": metrics.get("val_bin_accuracy", math.nan),
        "test_presence_auroc": metrics.get("test_presence_auroc", math.nan),
        "test_presence_auprc": metrics.get("test_presence_auprc", math.nan),
        "test_hotspot_auprc_present_only": metrics.get("test_hotspot_auprc", math.nan),
        "test_bin_accuracy": metrics.get("test_bin_accuracy", math.nan),
        "bridge_metric_name": bridge.bridge_metric_name,
        "bridge_val_metric": bridge.bridge_val_metric,
        "potentially_redundant_with_metadata": int(bridge.redundant_flag),
        "redundant_components": ",".join(bridge.redundant_components),
    }


def bridge_summary_row(
    gene_type: str,
    k: int,
    target_representation: str,
    bridge_feature_set: str,
    bridge_features: pd.DataFrame,
    bridge: BridgeArtifacts,
) -> dict[str, Any]:
    finite_details = [float(value) for value in bridge.detail_values if math.isfinite(float(value))]
    row: dict[str, Any] = {
        "gene_type": gene_type,
        "K": k,
        "target_representation": target_representation,
        "bridge_feature_set": bridge_feature_set,
        "bridge_feature_description": describe_bridge_features(bridge_feature_set),
        "bridge_metric_name": bridge.bridge_metric_name,
        "bridge_val_metric": bridge.bridge_val_metric,
        "bridge_train_n": bridge.train_n,
        "bridge_val_n": bridge.val_n,
        "bridge_feature_count": int(bridge_features.shape[1]),
        "bridge_detail_mean": float(np.mean(finite_details)) if finite_details else math.nan,
        "bridge_detail_std": float(np.std(finite_details, ddof=1)) if len(finite_details) > 1 else math.nan,
        "bridge_detail_min": float(np.min(finite_details)) if finite_details else math.nan,
        "bridge_detail_max": float(np.max(finite_details)) if finite_details else math.nan,
        "bridge_detail_values": json.dumps(bridge.detail_values),
        "potentially_redundant_with_metadata": int(bridge.redundant_flag),
        "redundant_components": ",".join(bridge.redundant_components),
        "model_dir": str(bridge.model_dir),
    }
    for name, value in zip(bridge.detail_names, bridge.detail_values):
        row[name] = value
    return row


def describe_bridge_features(bridge_feature_set: str) -> str:
    if bridge_feature_set == "spatio_only":
        return "eDNA metadata only: lat/lon basis, day-of-year, depth, gear"
    if bridge_feature_set == "spatio_granite":
        return "eDNA metadata plus eDNA Granite embeddings"
    if bridge_feature_set == "none":
        return "not applicable; fish baseline does not train an eDNA bridge"
    return bridge_feature_set


def describe_fish_features(fish_combo: str) -> str:
    if fish_combo == "fish_metadata_baseline":
        return "CatBoost metadata preset only"
    if fish_combo in {"fish_granite_baseline", "baseline"}:
        return "CatBoost metadata preset plus fish Granite embeddings"
    if fish_combo == "edna_only":
        return "predicted eDNA/NMF features only"
    if fish_combo == "spatio_plus_edna":
        return "CatBoost metadata preset plus predicted eDNA/NMF features"
    if fish_combo == "granite_plus_edna":
        return "CatBoost metadata preset plus fish Granite embeddings plus predicted eDNA/NMF features"
    return fish_combo


def resolve_fish_targets(fish_df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    if args.fish_target_columns:
        targets = normalize_requested_targets(fish_df, args.fish_target_columns)
        validate_requested_targets(fish_df, targets)
        return targets
    if args.fish_target_columns_file:
        raw_targets = [line.strip() for line in args.fish_target_columns_file.read_text().splitlines() if line.strip()]
        targets = normalize_requested_targets(fish_df, raw_targets)
        validate_requested_targets(fish_df, targets)
        return targets
    candidates = infer_fish_target_candidates(fish_df, args)
    return candidates[: args.max_fish_targets] if args.max_fish_targets else candidates


def normalize_requested_targets(fish_df: pd.DataFrame, targets: list[str]) -> list[str]:
    normalized = []
    for target in targets:
        if target in fish_df.columns:
            normalized.append(target)
            continue
        prefixed = f"target_{target}"
        if prefixed in fish_df.columns:
            normalized.append(prefixed)
            continue
        normalized.append(target)
    return normalized


def validate_requested_targets(fish_df: pd.DataFrame, targets: list[str]) -> None:
    missing = [target for target in targets if target not in fish_df.columns]
    if missing:
        raise SystemExit(f"Requested fish target columns are missing from fish table: {', '.join(missing)}")


def infer_fish_target_candidates(fish_df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    excluded = set(NON_TARGET_COLUMNS) | set(embedding_columns(fish_df))
    excluded.update(col for col in fish_df.columns if col.startswith("emb_") or col.startswith("granite_pooled_"))
    candidates = []
    for col in fish_df.columns:
        if col in excluded or col.startswith("ecology_pred_") or col.startswith("embedding_PC") or col.startswith("pca_"):
            continue
        if is_non_species_target_column(col):
            continue
        stats_row = fish_target_stats(fish_df[col])
        if stats_row["finite_count"] >= args.min_fish_rows and stats_row["positive_count"] > 0:
            candidates.append(col)
    return candidates


def is_non_species_target_column(col: str) -> bool:
    if col.endswith("_present"):
        return True
    if col in NON_SPECIES_TARGET_NAMES:
        return True
    if col.startswith("target_"):
        unprefixed = col.removeprefix("target_")
        return unprefixed in NON_SPECIES_TARGET_NAMES
    return False


def fish_target_report(fish_df: pd.DataFrame, selected_targets: list[str], args: argparse.Namespace) -> pd.DataFrame:
    inferred = set(infer_fish_target_candidates(fish_df, args))
    selected = set(selected_targets)
    report_columns = []
    for col in fish_df.columns:
        if col in selected or col in inferred:
            report_columns.append(col)
    rows = []
    for col in report_columns:
        row = {
            "target": col,
            "display_target": display_target_name(col),
            "selected": int(col in selected),
            "inferred_candidate": int(col in inferred),
        }
        row.update(fish_target_stats(fish_df[col]))
        row["usable_for_cv"] = int(
            row["finite_count"] >= args.min_fish_rows
            and row["positive_count"] >= args.cv_folds
            and row["zero_count"] >= args.cv_folds
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["selected", "usable_for_cv", "positive_count"], ascending=[False, False, False])


def fish_split_bin_prevalence(
    fish_df: pd.DataFrame,
    target_columns: list[str],
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    hotspot_quantile: float,
) -> pd.DataFrame:
    rows = []
    for target in target_columns:
        counts = target_values(fish_df, target)
        threshold = hotspot_threshold(counts[np.asarray(train_idx, dtype=int)], hotspot_quantile)
        bins = abundance_bins(counts, threshold)
        for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
            idx = np.asarray([i for i in indices if bins[i] >= 0], dtype=int)
            split_bins = bins[idx] if len(idx) else np.array([], dtype=np.int32)
            present = split_bins > 0
            rows.append(
                {
                    "split": split,
                    "target": target,
                    "display_target": display_target_name(target),
                    "n": int(len(split_bins)),
                    "zero_n": int((split_bins == 0).sum()),
                    "present_n": int(present.sum()),
                    "hotspot_n": int((split_bins == 2).sum()),
                    "presence_prevalence": float(present.mean()) if len(split_bins) else math.nan,
                    "hotspot_prevalence": float((split_bins == 2).mean()) if len(split_bins) else math.nan,
                    "hotspot_threshold": threshold,
                }
            )
    return pd.DataFrame(rows)


def fish_target_stats(series: pd.Series) -> dict[str, int]:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.notna()
    positive = finite & (values > 0)
    zero = finite & (values <= 0)
    return {
        "finite_count": int(finite.sum()),
        "positive_count": int(positive.sum()),
        "zero_count": int(zero.sum()),
    }


def display_target_name(target: str) -> str:
    if target.startswith("target_"):
        return target.removeprefix("target_")
    return target


def dataframe_to_rows(df: pd.DataFrame) -> list[dict[str, str]]:
    out = []
    for record in df.to_dict(orient="records"):
        row = {}
        for key, value in record.items():
            if pd.isna(value):
                row[key] = ""
            else:
                row[key] = str(value)
        out.append(row)
    return out


def target_values(fish_df: pd.DataFrame, target: str) -> np.ndarray:
    return pd.to_numeric(fish_df[target], errors="coerce").to_numpy(dtype=np.float32)


def hotspot_threshold(counts: np.ndarray, quantile: float) -> float:
    positives = counts[np.isfinite(counts) & (counts > 0)]
    return float(np.quantile(positives, quantile)) if len(positives) else 1.0


def abundance_bins(counts: np.ndarray, threshold: float) -> np.ndarray:
    bins = np.full(len(counts), -1, dtype=np.int32)
    finite = np.isfinite(counts)
    bins[finite & (counts <= 0)] = 0
    bins[finite & (counts > 0)] = 1
    bins[finite & (counts >= threshold)] = 2
    return bins


def cat_feature_names(features: pd.DataFrame) -> list[str]:
    return [GEAR_COLUMN] if GEAR_COLUMN in features.columns else []


def stratified_train_val_indices(labels: np.ndarray, seed: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labels))
    counts = np.bincount(labels)
    stratify = labels if len(counts) > 1 and counts[counts > 0].min() >= 2 else None
    train_idx, val_idx = train_test_split(indices, test_size=val_fraction, random_state=seed, stratify=stratify)
    return np.asarray(train_idx), np.asarray(val_idx)


def random_train_val_indices(n: int, seed: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(n)
    train_idx, val_idx = train_test_split(indices, test_size=val_fraction, random_state=seed)
    return np.asarray(train_idx), np.asarray(val_idx)


def expand_probs(classes, probs: np.ndarray) -> np.ndarray:
    expanded = np.zeros((probs.shape[0], 3), dtype=np.float32)
    for col_idx, cls in enumerate(classes):
        cls_int = int(cls)
        if 0 <= cls_int < 3:
            expanded[:, cls_int] = probs[:, col_idx]
    return expanded


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(roc_auc_score(y_true, y_score))


def binary_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(average_precision_score(y_true, y_score))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return math.nan if ss_tot <= 0 else 1.0 - ss_res / ss_tot


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return math.nan, math.nan
    result = stats.spearmanr(x[mask], y[mask])
    return float(result.correlation), float(result.pvalue)


def mean_metric(rows: list[dict[str, float]], metric: str) -> float:
    values = [row[metric] for row in rows if metric in row and math.isfinite(row[metric])]
    return float(np.mean(values)) if values else math.nan


def std_metric(rows: list[dict[str, float]], metric: str) -> float:
    values = [row[metric] for row in rows if metric in row and math.isfinite(row[metric])]
    return float(np.std(values, ddof=1)) if len(values) > 1 else math.nan


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_union_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_top_configs(rows: list[dict[str, Any]], top_n: int) -> None:
    ranked = sorted(rows, key=lambda row: safe_sort_value(row.get("val_hotspot_auprc_present_only")), reverse=True)[:top_n]
    print(f"\n=== Top {top_n} configs by val_hotspot_auprc_present_only ===", flush=True)
    for idx, row in enumerate(ranked, start=1):
        print(
            f"{idx}. gene_type={row['gene_type']} K={row['K']} target={row['target_representation']} "
            f"bridge_features={row['bridge_feature_set']} fish_combo={row['fish_feature_combo']} "
            f"val_hotspot_auprc={format_float(row['val_hotspot_auprc_present_only'])} "
            f"val_presence_auprc={format_float(row['val_presence_auprc'])} "
            f"bridge_val={format_float(row['bridge_val_metric'])}",
            flush=True,
        )


def safe_sort_value(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return -math.inf
    return value if math.isfinite(value) else -math.inf


def format_float(value: Any) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(value) else f"{value:.4f}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def write_feature_names(path: Path, feature_names: list[str]) -> None:
    with path.open("w") as f:
        for name in feature_names:
            f.write(f"{name}\n")


def read_feature_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def import_catboost():
    try:
        import catboost
        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required for edna_nmf_bridge.py") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fish-csv", type=Path, default=DEFAULT_FISH_MANIFEST)
    parser.add_argument("--fish-bundle", type=Path, help="Zip from extract_granite_fish_embeddings.py containing metadata.csv and embeddings.npy.")
    parser.add_argument("--fish-embeddings-npy", type=Path)
    parser.add_argument("--fish-target-columns", nargs="+")
    parser.add_argument("--fish-target-columns-file", type=Path)
    parser.add_argument("--max-fish-targets", type=int, default=10)
    parser.add_argument("--min-fish-rows", type=int, default=50)
    parser.add_argument("--edna-embeddings-npy", type=str, help="Optional .npy path. May use {gene_type} and {K} placeholders.")
    parser.add_argument("--edna-embedding-manifest-csv", type=str, help="Optional eDNA Granite manifest aligned to --edna-embeddings-npy; joined to NMF rows by group_id.")
    parser.add_argument("--nmf-dir", type=Path, default=NMF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_OUT_DIR / "edna_nmf_bridge_results.csv")
    parser.add_argument("--bridge-summary-csv", type=Path)
    parser.add_argument("--target-metrics-csv", type=Path)
    parser.add_argument("--gene-types", nargs="+", choices=GENE_TYPES, default=list(GENE_TYPES))
    parser.add_argument("--k-values", nargs="+", type=int, default=list(K_VALUES))
    parser.add_argument("--target-representations", nargs="+", choices=TARGET_REPRESENTATIONS, default=list(TARGET_REPRESENTATIONS))
    parser.add_argument("--bridge-feature-sets", nargs="+", choices=BRIDGE_FEATURE_SETS, default=list(BRIDGE_FEATURE_SETS))
    parser.add_argument("--fish-feature-combos", nargs="+", choices=FISH_FEATURE_COMBOS + LEGACY_FISH_FEATURE_COMBOS, default=list(FISH_FEATURE_COMBOS))
    parser.add_argument("--fish-target-report-csv", type=Path)
    parser.add_argument("--fish-split-report-csv", type=Path)
    parser.add_argument("--target-probe-only", action="store_true", help="Resolve fish targets, write the target report, and exit before model training.")
    parser.add_argument("--dry_run", action="store_true", help="Run only 16S K=10 soft_probs spatio_granite.")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--bridge-val-fraction", type=float, default=0.2)
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--verbose-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    main()
