#!/usr/bin/env python3
"""Train Granite fish classifiers for species-specific abundance bins.

Bins are computed per target from train-split counts:
  0 = count is zero
  1 = present but below the train positive-count 75th percentile
  2 = hotspot, present and >= the train positive-count 75th percentile
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from train_granite_fish_classifier import auprc, auroc, sigmoid_np
    from train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        DEFAULT_MANIFEST,
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        compute_metadata_normalization,
        load_training_rows,
        metadata_vector,
        pool_encoder_outputs,
        print_metadata_normalization,
        resolve_metadata_features,
    )
except ModuleNotFoundError:
    from fish.train_granite_fish_classifier import auprc, auroc, sigmoid_np
    from fish.train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        DEFAULT_MANIFEST,
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        compute_metadata_normalization,
        load_training_rows,
        metadata_vector,
        pool_encoder_outputs,
        print_metadata_normalization,
        resolve_metadata_features,
    )


BIN_NAMES = ("zero", "present", "hotspot")
CATEGORICAL_METADATA_FEATURES = {"source_dataset", "gear", "region", "sub_region"}


class AttentionPool(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(embed_dim))
        nn.init.normal_(self.query, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(tokens @ self.query, dim=1)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=1)


def pool_backbone_features(
    outputs,
    pooling_mode: str,
    attention_pool: AttentionPool | None,
    num_spatial_tokens: int,
) -> torch.Tensor:
    if pooling_mode == "mean":
        return pool_encoder_outputs(outputs)

    tokens = encoder_outputs_to_tokens(outputs)
    spatial_tokens = drop_cls_token_if_present(tokens)

    if pooling_mode == "cls":
        return tokens[:, 0, :]
    if pooling_mode == "attention":
        if attention_pool is None:
            raise RuntimeError("Attention pooling was requested but the attention pool module is missing.")
        return attention_pool(spatial_tokens)
    if pooling_mode == "spatial_tokens":
        return select_spatial_tokens(spatial_tokens, num_spatial_tokens).flatten(start_dim=1)
    raise ValueError(f"Unsupported pooling mode: {pooling_mode}")


def encoder_outputs_to_tokens(outputs) -> torch.Tensor:
    if isinstance(outputs, dict):
        for key in ("last_hidden_state", "features", "x", "out"):
            if key in outputs:
                outputs = outputs[key]
                break
        else:
            outputs = next(value for value in outputs.values() if isinstance(value, torch.Tensor))

    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        x = outputs.last_hidden_state
    elif isinstance(outputs, (tuple, list)):
        x = outputs[-1]
    else:
        x = outputs

    if x.ndim == 5:
        return x.flatten(2).transpose(1, 2)
    if x.ndim == 4:
        return x.flatten(2).transpose(1, 2)
    if x.ndim == 3:
        return x
    if x.ndim == 2:
        return x.unsqueeze(1)
    raise RuntimeError(f"Do not know how to make tokens from backbone output with shape {tuple(x.shape)}")


def drop_cls_token_if_present(tokens: torch.Tensor) -> torch.Tensor:
    token_count = tokens.shape[1]
    if token_count > 1 and is_square(token_count - 1):
        return tokens[:, 1:, :]
    return tokens


def select_spatial_tokens(tokens: torch.Tensor, count: int) -> torch.Tensor:
    if count < 1:
        raise ValueError("--num-spatial-tokens must be >= 1 when using --pooling-mode spatial_tokens.")
    token_count = tokens.shape[1]
    if token_count == count:
        return tokens
    if token_count > count:
        indices = torch.linspace(0, token_count - 1, steps=count, device=tokens.device).round().long()
        return tokens.index_select(1, indices)
    pad = tokens[:, -1:, :].expand(-1, count - token_count, -1)
    return torch.cat([tokens, pad], dim=1)


def is_square(value: int) -> bool:
    root = int(math.sqrt(value))
    return root * root == value


class FishBinDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        target_columns: list[str],
        nan_fill_value: float,
        metadata_features: list[str] | None = None,
        ecology_features: list[str] | None = None,
        metadata_only: bool = False,
    ) -> None:
        self.rows = rows
        self.target_columns = target_columns
        self.nan_fill_value = nan_fill_value
        self.metadata_features = metadata_features or []
        self.ecology_features = ecology_features or []
        self.metadata_only = metadata_only
        self.metadata_mean: np.ndarray | None = None
        self.metadata_std: np.ndarray | None = None
        self.metadata_transform: dict[str, Any] | None = None
        self.ecology_mean: np.ndarray | None = None
        self.ecology_std: np.ndarray | None = None
        self.hotspot_thresholds = np.ones(len(target_columns), dtype=np.float32)
        if self.metadata_only and not self.metadata_features:
            raise ValueError("--metadata-only requires metadata features.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        counts = np.array([target_count_value(row, col) for col in self.target_columns], dtype=np.float32)
        bins = counts_to_bins(counts, self.hotspot_thresholds)
        ecology = self.ecology_vector(row) if self.ecology_features else None
        if self.metadata_only:
            metadata = self.metadata_vector(row)
            if ecology is not None:
                return torch.zeros(1, dtype=torch.float32), torch.from_numpy(metadata), torch.from_numpy(ecology), torch.from_numpy(bins), torch.from_numpy(counts)
            return torch.zeros(1, dtype=torch.float32), torch.from_numpy(metadata), torch.from_numpy(bins), torch.from_numpy(counts)
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        data = np.nan_to_num(data, nan=self.nan_fill_value, posinf=self.nan_fill_value, neginf=self.nan_fill_value)
        if self.metadata_features:
            metadata = self.metadata_vector(row)
            if ecology is not None:
                return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(ecology), torch.from_numpy(bins), torch.from_numpy(counts)
            return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(bins), torch.from_numpy(counts)
        if ecology is not None:
            metadata = np.empty((0,), dtype=np.float32)
            return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(ecology), torch.from_numpy(bins), torch.from_numpy(counts)
        return torch.from_numpy(data), torch.from_numpy(bins), torch.from_numpy(counts)

    def set_metadata_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.metadata_mean = mean.astype(np.float32)
        self.metadata_std = std.astype(np.float32)

    def set_metadata_transform(self, transform: dict[str, Any]) -> None:
        self.metadata_transform = transform
        self.metadata_mean = np.asarray(transform["numeric_mean"], dtype=np.float32)
        self.metadata_std = np.asarray(transform["numeric_std"], dtype=np.float32)

    def set_ecology_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.ecology_mean = mean.astype(np.float32)
        self.ecology_std = std.astype(np.float32)

    def set_hotspot_thresholds(self, thresholds: np.ndarray) -> None:
        self.hotspot_thresholds = thresholds.astype(np.float32)

    def metadata_vector(self, row: dict[str, str]) -> np.ndarray:
        if self.metadata_transform is not None:
            return transformed_metadata_vector(row, self.metadata_transform)
        return metadata_vector(row, self.metadata_features, self.metadata_mean, self.metadata_std)

    def ecology_vector(self, row: dict[str, str]) -> np.ndarray:
        return metadata_vector(row, self.ecology_features, self.ecology_mean, self.ecology_std)


class GraniteFishBinClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        out_dim: int,
        model_structure: str,
        ordinal_loss: str,
        hidden_dim: int,
        dropout: float,
        head_architecture: str,
        freeze_backbone: bool,
        local_files_only: bool,
        metadata_dim: int,
        metadata_hidden_dim: int,
        metadata_embedding_dim: int,
        ecology_dim: int,
        ecology_hidden_dim: int,
        ecology_embedding_dim: int,
        metadata_only: bool,
        shared_head_hidden_dim: int,
        pooling_mode: str,
        num_spatial_tokens: int,
        backbone_checkpoint: Path | None = None,
    ) -> None:
        super().__init__()
        self.model_structure = model_structure
        self.ordinal_loss = ordinal_loss
        self.metadata_only = metadata_only
        self.pooling_mode = pooling_mode
        self.num_spatial_tokens = num_spatial_tokens
        self.backbone = None
        if not metadata_only:
            self.backbone, load_summary = build_granite_backbone(model_name, local_files_only)
            print(load_summary, flush=True)
            if backbone_checkpoint is not None:
                print(load_backbone_checkpoint(self.backbone, backbone_checkpoint), flush=True)
            if freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False

        self.attention_pool = None
        if not metadata_only and pooling_mode == "attention":
            self.attention_pool = AttentionPool(BACKBONE_EMBED_DIM)

        if metadata_only:
            head_input_dim = 0
        elif pooling_mode == "spatial_tokens":
            head_input_dim = BACKBONE_EMBED_DIM * num_spatial_tokens
        else:
            head_input_dim = BACKBONE_EMBED_DIM
        self.metadata_encoder = None
        if metadata_dim:
            self.metadata_encoder = nn.Sequential(
                nn.LayerNorm(metadata_dim),
                nn.Linear(metadata_dim, metadata_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(metadata_hidden_dim, metadata_embedding_dim),
                nn.GELU(),
            )
            head_input_dim += metadata_embedding_dim
        if metadata_only and self.metadata_encoder is None:
            raise ValueError("Metadata-only model requires metadata_dim > 0.")

        self.ecology_encoder = None
        if ecology_dim:
            self.ecology_encoder = nn.Sequential(
                nn.LayerNorm(ecology_dim),
                nn.Linear(ecology_dim, ecology_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ecology_hidden_dim, ecology_embedding_dim),
                nn.GELU(),
            )
            head_input_dim += ecology_embedding_dim

        self.shared_head = None
        head_dim = head_input_dim
        if shared_head_hidden_dim > 0:
            self.shared_head = nn.Sequential(
                nn.LayerNorm(head_input_dim),
                nn.Linear(head_input_dim, shared_head_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_dim = shared_head_hidden_dim

        def make_head(output_dim: int):
            return make_prediction_head(head_dim, hidden_dim, output_dim, dropout, head_architecture)

        if model_structure == "single":
            outputs_per_target = 2 if ordinal_loss == "coral" else 3
            self.bin_head = make_head(out_dim * outputs_per_target)
            self.outputs_per_target = outputs_per_target
        else:
            self.presence_head = make_head(out_dim)
            self.hotspot_head = make_head(out_dim)

    def forward(self, pixel_values: torch.Tensor, metadata: torch.Tensor | None = None, ecology: torch.Tensor | None = None):
        if self.metadata_only:
            if metadata is None:
                raise ValueError("Metadata-only model requires metadata.")
            features = self.metadata_encoder(metadata)
        else:
            outputs = call_backbone_encoder(self.backbone, pixel_values)
            features = pool_backbone_features(
                outputs,
                pooling_mode=self.pooling_mode,
                attention_pool=self.attention_pool,
                num_spatial_tokens=self.num_spatial_tokens,
            )
            if self.metadata_encoder is not None:
                if metadata is None:
                    raise ValueError("Metadata branch is enabled but no metadata tensor was provided.")
                features = torch.cat([features, self.metadata_encoder(metadata)], dim=1)
        if self.ecology_encoder is not None:
            if ecology is None:
                raise ValueError("Ecology branch is enabled but no ecology tensor was provided.")
            features = torch.cat([features, self.ecology_encoder(ecology)], dim=1)
        if self.shared_head is not None:
            features = self.shared_head(features)
        if self.model_structure == "single":
            logits = self.bin_head(features)
            return logits.reshape(logits.shape[0], -1, self.outputs_per_target)
        return self.presence_head(features), self.hotspot_head(features)


def main() -> None:
    args = parse_args()
    apply_feature_mode(args)
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rows, target_columns = load_training_rows(args)
    if args.require_finite_sst:
        rows = filter_rows_with_finite_sst(rows, args.sst_channel_index)
    if args.prepare_only:
        print("Prepared training rows; exiting before model training because --prepare-only was set.")
        return
    ecology_features = resolve_ecology_features(args, rows)
    print_ecology_feature_selection(args, ecology_features)
    metadata_features = resolve_metadata_features(args, rows)
    if args.ecology_fusion_mode == "metadata" and ecology_features:
        metadata_features = list(dict.fromkeys(metadata_features + ecology_features))
        ecology_features = []
    if metadata_features:
        print(f"Metadata branch enabled with {len(metadata_features)} features: {', '.join(metadata_features)}", flush=True)
    if ecology_features:
        print(f"Ecology branch enabled with {len(ecology_features)} features: {', '.join(ecology_features)}", flush=True)
    if args.metadata_only:
        print("Metadata-only mode enabled: skipping Granite backbone and tile tensors.", flush=True)

    dataset = FishBinDataset(rows, target_columns, args.nan_fill_value, metadata_features, ecology_features, args.metadata_only)
    train_ds, val_ds, test_ds = split_dataset(dataset, args.val_fraction, args.test_fraction, args.seed)
    hotspot_thresholds = compute_hotspot_thresholds(rows, target_columns, train_ds.indices, args.hotspot_quantile)
    dataset.set_hotspot_thresholds(hotspot_thresholds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_artifacts:
        write_hotspot_thresholds(args.out_dir / "hotspot_thresholds.csv", target_columns, hotspot_thresholds, args.hotspot_quantile)
    metadata_dim = 0
    if metadata_features:
        metadata_transform = fit_mlp_metadata_transform(rows, train_ds.indices, metadata_features)
        dataset.set_metadata_transform(metadata_transform)
        print_mlp_metadata_transform(metadata_transform)
        metadata_dim = len(metadata_transform["output_names"])
    if ecology_features:
        ecology_mean, ecology_std = compute_metadata_normalization(rows, train_ds.indices, ecology_features)
        dataset.set_ecology_normalization(ecology_mean, ecology_std)
        print_metadata_normalization(ecology_features, ecology_mean, ecology_std)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers) if test_ds is not None else None
    print(f"Split sizes: train={len(train_ds)} validation={len(val_ds)} test={len(test_ds) if test_ds else 0}", flush=True)
    if args.save_artifacts:
        write_split_bin_prevalence(args.out_dir / "split_bin_prevalence.csv", rows, target_columns, train_ds.indices, val_ds.indices, test_ds.indices if test_ds else [], hotspot_thresholds)

    model = GraniteFishBinClassifier(
        model_name=args.model_name,
        out_dim=len(target_columns),
        model_structure=args.model_structure,
        ordinal_loss=args.ordinal_loss,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        head_architecture=args.head_architecture,
        freeze_backbone=not args.train_backbone,
        local_files_only=args.local_files_only,
        metadata_dim=metadata_dim,
        metadata_hidden_dim=args.metadata_hidden_dim,
        metadata_embedding_dim=args.metadata_embedding_dim,
        ecology_dim=len(ecology_features),
        ecology_hidden_dim=args.ecology_hidden_dim,
        ecology_embedding_dim=args.ecology_embedding_dim,
        metadata_only=args.metadata_only,
        shared_head_hidden_dim=args.shared_head_hidden_dim,
        pooling_mode=args.pooling_mode,
        num_spatial_tokens=args.num_spatial_tokens,
        backbone_checkpoint=args.backbone_checkpoint,
    ).to(device)
    wandb_run = init_wandb(args, target_columns, metadata_features, ecology_features, len(train_ds), len(val_ds), len(test_ds) if test_ds else 0)

    if args.hierarchical_training_mode == "presence_then_hotspot":
        best_val, final_epoch = train_presence_then_hotspot(
            model,
            train_loader,
            val_loader,
            test_loader,
            rows,
            val_ds,
            target_columns,
            metadata_features,
            ecology_features,
            dataset,
            device,
            args,
            wandb_run,
        )
    else:
        best_val, final_epoch = train_joint(
            model,
            train_loader,
            val_loader,
            test_loader,
            rows,
            val_ds,
            target_columns,
            metadata_features,
            ecology_features,
            dataset,
            device,
            args,
            wandb_run,
        )

    if args.save_artifacts:
        save_checkpoint(args.out_dir / "last_fish_bin_classifier.pt", model, args, target_columns, metadata_features, ecology_features, dataset, final_epoch, best_val)
    if wandb_run is not None:
        wandb_run.summary["best_val_loss"] = best_val
        wandb_run.finish()
    print(f"Best validation loss: {best_val:.5f}")
    print(f"Outputs: {args.out_dir}")


def load_backbone_checkpoint(backbone: nn.Module, checkpoint_path: Path) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint is not a dict: {checkpoint_path}")
    state = checkpoint.get("backbone_merged_state_dict") or checkpoint.get("backbone_state_dict")
    state_name = "backbone_merged_state_dict" if "backbone_merged_state_dict" in checkpoint else "backbone_state_dict"
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint does not contain a backbone state dict: {checkpoint_path}")
    model_state = backbone.state_dict()
    loadable = {}
    skipped_details = []
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            skipped_details.append((key, f"non-tensor value ({type(value).__name__})"))
            continue
        if key not in model_state:
            skipped_details.append((key, "no matching backbone key"))
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            skipped_details.append((key, f"checkpoint {tuple(value.shape)} != model {tuple(model_state[key].shape)}"))
            continue
        loadable[key] = value
    if not loadable:
        raise RuntimeError(f"No checkpoint tensors matched the Granite backbone: {checkpoint_path}")
    incompatible = backbone.load_state_dict(loadable, strict=False)
    skipped = len(skipped_details)
    summary = (
        f"Loaded continued-pretraining backbone checkpoint from {checkpoint_path}; "
        f"state={state_name}, loaded_tensors={len(loadable):,}, skipped_tensors={skipped:,}, "
        f"missing_keys={len(incompatible.missing_keys):,}, unexpected_keys={len(incompatible.unexpected_keys):,}"
    )
    if skipped_details:
        skipped_lines = "\n".join(f"  - {key}: {reason}" for key, reason in skipped_details)
        summary = f"{summary}\nSkipped continued-pretraining checkpoint tensors:\n{skipped_lines}"
    return summary


def filter_rows_with_finite_sst(rows: list[dict[str, str]], sst_channel_index: int) -> list[dict[str, str]]:
    kept = []
    all_finite = all_nan = partial_nan = read_error = 0
    for row in rows:
        try:
            with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
                data = z["data"]
                sst = data[sst_channel_index]
                finite_fraction = float(np.isfinite(sst).mean())
        except Exception:
            read_error += 1
            continue
        if finite_fraction == 1.0:
            all_finite += 1
            kept.append(row)
        elif finite_fraction == 0.0:
            all_nan += 1
        else:
            partial_nan += 1
    print(
        "Finite-SST filter: "
        f"input_rows={len(rows):,}, kept={len(kept):,}, dropped={len(rows) - len(kept):,}, "
        f"fully_finite={all_finite:,}, all_nan={all_nan:,}, partial_nan={partial_nan:,}, "
        f"read_error={read_error:,}, sst_channel_index={sst_channel_index}",
        flush=True,
    )
    if not kept:
        raise SystemExit("No rows remain after --require-finite-sst filtering.")
    return kept


def train_joint(
    model,
    train_loader,
    val_loader,
    test_loader,
    rows,
    val_ds,
    target_columns,
    metadata_features,
    ecology_features,
    dataset,
    device,
    args,
    wandb_run,
):
    optimizer = make_optimizer(model, args)
    best_val = math.inf
    all_metrics = []
    final_epoch = args.epochs
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, args, stage="joint")
        val_loss, val_outputs, val_bins, val_counts = evaluate(model, val_loader, device, args, stage="joint")
        val_metrics, test_metrics = collect_epoch_metrics(
            model, test_loader, device, args, target_columns, epoch, val_outputs, val_bins, val_counts
        )
        all_metrics.extend(val_metrics)
        all_metrics.extend(test_metrics)
        if args.save_artifacts:
            write_csv(args.out_dir / "bin_metrics_by_epoch.csv", all_metrics)
            write_prediction_csv(args.out_dir / "validation_bin_predictions_last.csv", val_ds, rows, target_columns, val_outputs, val_bins, val_counts, args)
        print_epoch_summary(epoch, train_loss, val_loss, val_metrics, test_metrics, stage="joint")
        log_wandb_epoch(wandb_run, epoch, train_loss, val_loss, val_metrics, test_metrics, optimizer, stage="joint")
        if val_loss < best_val:
            best_val = val_loss
            if args.save_artifacts:
                save_checkpoint(args.out_dir / "best_fish_bin_classifier.pt", model, args, target_columns, metadata_features, ecology_features, dataset, epoch, best_val)
                write_prediction_csv(args.out_dir / "validation_bin_predictions_best.csv", val_ds, rows, target_columns, val_outputs, val_bins, val_counts, args)
        if epoch == args.epochs:
            print_metrics_table(val_metrics, f"Final validation bin metrics at epoch {epoch:03d}")
            if test_metrics:
                print_metrics_table(test_metrics, f"Final test bin metrics at epoch {epoch:03d}")
            print_final_metric_lines(val_metrics, test_metrics)
    return best_val, final_epoch


def train_presence_then_hotspot(
    model,
    train_loader,
    val_loader,
    test_loader,
    rows,
    val_ds,
    target_columns,
    metadata_features,
    ecology_features,
    dataset,
    device,
    args,
    wandb_run,
):
    if args.model_structure != "hierarchical":
        raise SystemExit("--hierarchical-training-mode presence_then_hotspot requires --model-structure hierarchical.")
    if model.shared_head is None:
        raise SystemExit("--hierarchical-training-mode presence_then_hotspot requires --shared-head-hidden-dim > 0.")

    presence_epochs = args.presence_epochs if args.presence_epochs > 0 else args.epochs
    hotspot_epochs = args.hotspot_epochs if args.hotspot_epochs > 0 else args.epochs
    print(
        "Hierarchical training mode: presence_then_hotspot. "
        f"Stage 1 trains shared trunk + presence head for {presence_epochs} epochs; "
        f"stage 2 freezes trunk and trains hotspot head for {hotspot_epochs} epochs.",
        flush=True,
    )

    set_stage_trainable(model, args, stage="presence")
    optimizer = make_optimizer(model, args)
    best_val = math.inf
    global_epoch = 0
    for stage_epoch in range(1, presence_epochs + 1):
        global_epoch += 1
        train_loss = run_epoch(model, train_loader, optimizer, device, args, stage="presence")
        val_loss, val_outputs, val_bins, val_counts = evaluate(model, val_loader, device, args, stage="presence")
        val_metrics, test_metrics = collect_epoch_metrics(
            model, test_loader, device, args, target_columns, global_epoch, val_outputs, val_bins, val_counts
        )
        print_epoch_summary(global_epoch, train_loss, val_loss, val_metrics, test_metrics, stage=f"presence:{stage_epoch}")
        log_wandb_epoch(wandb_run, global_epoch, train_loss, val_loss, val_metrics, test_metrics, optimizer, stage="presence")

    set_stage_trainable(model, args, stage="hotspot")
    optimizer = make_optimizer(model, args)
    final_val_metrics = []
    final_test_metrics = []
    final_val_outputs = final_val_bins = final_val_counts = None
    for stage_epoch in range(1, hotspot_epochs + 1):
        global_epoch += 1
        train_loss = run_epoch(model, train_loader, optimizer, device, args, stage="hotspot")
        val_loss, val_outputs, val_bins, val_counts = evaluate(model, val_loader, device, args, stage="hotspot")
        val_metrics, test_metrics = collect_epoch_metrics(
            model, test_loader, device, args, target_columns, global_epoch, val_outputs, val_bins, val_counts
        )
        final_val_metrics, final_test_metrics = val_metrics, test_metrics
        final_val_outputs, final_val_bins, final_val_counts = val_outputs, val_bins, val_counts
        print_epoch_summary(global_epoch, train_loss, val_loss, val_metrics, test_metrics, stage=f"hotspot:{stage_epoch}")
        log_wandb_epoch(wandb_run, global_epoch, train_loss, val_loss, val_metrics, test_metrics, optimizer, stage="hotspot")
        if val_loss < best_val:
            best_val = val_loss
            if args.save_artifacts:
                save_checkpoint(args.out_dir / "best_fish_bin_classifier.pt", model, args, target_columns, metadata_features, ecology_features, dataset, global_epoch, best_val)

    if args.save_artifacts and final_val_outputs is not None:
        write_prediction_csv(args.out_dir / "validation_bin_predictions_last.csv", val_ds, rows, target_columns, final_val_outputs, final_val_bins, final_val_counts, args)
    print_metrics_table(final_val_metrics, f"Final validation bin metrics at epoch {global_epoch:03d}")
    if final_test_metrics:
        print_metrics_table(final_test_metrics, f"Final test bin metrics at epoch {global_epoch:03d}")
    print_final_metric_lines(final_val_metrics, final_test_metrics)
    return best_val, global_epoch


def collect_epoch_metrics(model, test_loader, device, args, target_columns, epoch, val_outputs, val_bins, val_counts):
    val_metrics = bin_metrics(val_outputs, val_bins, val_counts, target_columns, epoch, "val", args)
    test_metrics = []
    if test_loader is not None:
        _, test_outputs, test_bins, test_counts = evaluate(model, test_loader, device, args, stage="joint")
        test_metrics = bin_metrics(test_outputs, test_bins, test_counts, target_columns, epoch, "test", args)
    return val_metrics, test_metrics


def make_optimizer(model, args):
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters for current training stage.")
    return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)


def set_stage_trainable(model, args, stage: str) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if stage == "presence":
        set_module_trainable(model.backbone, args.train_backbone)
        set_module_trainable(model.metadata_encoder, True)
        set_module_trainable(model.ecology_encoder, True)
        set_module_trainable(model.shared_head, True)
        set_module_trainable(model.presence_head, True)
        set_module_trainable(model.hotspot_head, False)
    elif stage == "hotspot":
        set_module_trainable(model.backbone, False)
        set_module_trainable(model.metadata_encoder, False)
        set_module_trainable(model.ecology_encoder, False)
        set_module_trainable(model.shared_head, False)
        set_module_trainable(model.presence_head, False)
        set_module_trainable(model.hotspot_head, True)
    else:
        raise ValueError(stage)
    trainable_count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Training stage '{stage}' trainable parameters: {trainable_count:,}", flush=True)


def set_module_trainable(module, trainable: bool) -> None:
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad = trainable


def run_epoch(model, loader, optimizer, device, args, stage: str = "joint") -> float:
    model.train()
    total = 0.0
    total_n = 0
    for batch in loader:
        pixel_values, metadata, ecology, bins, _ = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        ecology = ecology.to(device, non_blocking=True) if ecology is not None else None
        bins = bins.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(pixel_values, metadata, ecology)
        loss = bin_loss(outputs, bins, args, stage=stage)
        loss.backward()
        optimizer.step()
        n = bins.shape[0]
        total += float(loss.detach()) * n
        total_n += n
    return total / max(total_n, 1)


@torch.no_grad()
def evaluate(model, loader, device, args, stage: str = "joint"):
    model.eval()
    total = 0.0
    total_n = 0
    output_batches = []
    bin_batches = []
    count_batches = []
    for batch in loader:
        pixel_values, metadata, ecology, bins, counts = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        ecology = ecology.to(device, non_blocking=True) if ecology is not None else None
        bins_device = bins.to(device, non_blocking=True)
        outputs = model(pixel_values, metadata, ecology)
        loss = bin_loss(outputs, bins_device, args, stage=stage)
        total += float(loss) * bins.shape[0]
        total_n += bins.shape[0]
        output_batches.append(outputs_to_numpy(outputs, args))
        bin_batches.append(bins.numpy())
        count_batches.append(counts.numpy())
    return total / max(total_n, 1), concat_outputs(output_batches, args), np.concatenate(bin_batches), np.concatenate(count_batches)


def bin_loss(outputs, bins, args, stage: str = "joint"):
    valid = bins >= 0
    if args.model_structure == "hierarchical":
        presence_logits, hotspot_logits = outputs
        presence = (bins > 0).float()
        hotspot = (bins == 2).float()
        presence_target = smooth_binary_targets(presence, args.label_smoothing)
        hotspot_target = smooth_binary_targets(hotspot, args.label_smoothing)
        presence_loss_raw = nn.functional.binary_cross_entropy_with_logits(presence_logits, presence_target, reduction="none")
        presence_loss = masked_mean(presence_loss_raw, valid)
        if stage == "presence":
            return presence_loss
        present_mask = (presence > 0.5) & valid
        if present_mask.any():
            hotspot_loss = nn.functional.binary_cross_entropy_with_logits(hotspot_logits[present_mask], hotspot_target[present_mask])
        else:
            hotspot_loss = hotspot_logits.sum() * 0.0
        if stage == "hotspot":
            return hotspot_loss
        return presence_loss + args.hotspot_loss_weight * hotspot_loss
    if args.ordinal_loss == "ce":
        logits = outputs
        valid_flat = valid.reshape(-1)
        if not valid_flat.any():
            return logits.sum() * 0.0
        return nn.functional.cross_entropy(
            logits.reshape(-1, 3)[valid_flat],
            bins.long().reshape(-1)[valid_flat],
            label_smoothing=args.label_smoothing,
        )
    logits = outputs
    threshold_targets = torch.stack([(bins > 0).float(), (bins > 1).float()], dim=-1)
    threshold_targets = smooth_binary_targets(threshold_targets, args.label_smoothing)
    loss_raw = nn.functional.binary_cross_entropy_with_logits(logits, threshold_targets, reduction="none")
    return masked_mean(loss_raw, valid.unsqueeze(-1).expand_as(loss_raw))


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype, device=values.device)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def make_prediction_head(head_dim: int, hidden_dim: int, output_dim: int, dropout: float, architecture: str) -> nn.Sequential:
    if architecture == "linear":
        return nn.Sequential(nn.LayerNorm(head_dim), nn.Linear(head_dim, output_dim))
    if architecture == "small":
        small_dim = max(16, hidden_dim // 2)
        return nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, small_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(small_dim, output_dim),
        )
    if architecture == "original":
        return nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Linear(head_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )
    raise ValueError(f"Unknown head architecture: {architecture}")


def smooth_binary_targets(targets: torch.Tensor, smoothing: float) -> torch.Tensor:
    if smoothing <= 0.0:
        return targets
    smoothing = min(max(float(smoothing), 0.0), 1.0)
    return targets * (1.0 - smoothing) + 0.5 * smoothing


def outputs_to_numpy(outputs, args):
    if args.model_structure == "hierarchical":
        presence_logits, hotspot_logits = outputs
        return {
            "presence_prob": sigmoid_np(presence_logits.detach().cpu().numpy()),
            "hotspot_given_present_prob": sigmoid_np(hotspot_logits.detach().cpu().numpy()),
        }
    if args.ordinal_loss == "ce":
        probs = torch.softmax(outputs, dim=-1).detach().cpu().numpy()
        return {"class_prob": probs}
    ordinal_probs = sigmoid_np(outputs.detach().cpu().numpy())
    p_gt0 = ordinal_probs[:, :, 0]
    p_gt1 = np.minimum(ordinal_probs[:, :, 1], p_gt0)
    p0 = 1.0 - p_gt0
    p2 = p_gt1
    p1 = np.maximum(0.0, p_gt0 - p_gt1)
    class_prob = np.stack([p0, p1, p2], axis=-1)
    class_prob = class_prob / np.clip(class_prob.sum(axis=-1, keepdims=True), 1e-8, None)
    return {"class_prob": class_prob, "ordinal_prob": ordinal_probs}


def concat_outputs(batches, args):
    keys = batches[0].keys()
    return {key: np.concatenate([batch[key] for batch in batches], axis=0) for key in keys}


def bin_metrics(outputs, bins, counts, target_columns, epoch, split, args):
    rows = []
    for idx, target in enumerate(target_columns):
        valid = bins[:, idx] >= 0
        y_bin = bins[valid, idx].astype(np.int32)
        target_counts = counts[valid, idx]
        y_presence = (y_bin > 0).astype(np.int32)
        y_hotspot = (y_bin == 2).astype(np.int32)
        if args.model_structure == "hierarchical":
            presence_prob = outputs["presence_prob"][valid, idx]
            hotspot_given = outputs["hotspot_given_present_prob"][valid, idx]
            hotspot_prob = presence_prob * hotspot_given
            class_prob = np.stack([1.0 - presence_prob, presence_prob * (1.0 - hotspot_given), hotspot_prob], axis=1)
        else:
            class_prob = outputs["class_prob"][valid, idx, :]
            presence_prob = 1.0 - class_prob[:, 0]
            hotspot_prob = class_prob[:, 2]
            hotspot_given = hotspot_prob / np.clip(presence_prob, 1e-8, None)
        pred_bin = class_prob.argmax(axis=1) if len(y_bin) else np.empty((0,), dtype=np.int64)
        present_mask = y_presence == 1
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "target": target,
                "n": int(len(y_bin)),
                "zero_n": int((y_bin == 0).sum()),
                "present_n": int((y_bin > 0).sum()),
                "hotspot_n": int((y_bin == 2).sum()),
                "presence_prevalence": float(y_presence.mean()) if len(y_presence) else math.nan,
                "hotspot_prevalence": float(y_hotspot.mean()) if len(y_hotspot) else math.nan,
                "presence_auroc": auroc(y_presence, presence_prob),
                "presence_auprc": auprc(y_presence, presence_prob),
                "hotspot_auroc_overall": auroc(y_hotspot, hotspot_prob),
                "hotspot_auprc_overall": auprc(y_hotspot, hotspot_prob),
                "hotspot_auroc_present_only": auroc(y_hotspot[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
                "hotspot_auprc_present_only": auprc(y_hotspot[present_mask], hotspot_given[present_mask]) if present_mask.any() else math.nan,
                "hotspot_prevalence_present_only": float(y_hotspot[present_mask].mean()) if present_mask.any() else math.nan,
                "bin_accuracy": float((pred_bin == y_bin).mean()) if len(y_bin) else math.nan,
                "mean_count_zero_bin": mean_or_nan(target_counts[y_bin == 0]),
                "mean_count_present_bin": mean_or_nan(target_counts[y_bin == 1]),
                "mean_count_hotspot_bin": mean_or_nan(target_counts[y_bin == 2]),
            }
        )
    return rows


def compute_hotspot_thresholds(rows, target_columns, train_indices, quantile):
    thresholds = []
    for target in target_columns:
        positives = np.array([target_count_value(rows[int(idx)], target) for idx in train_indices], dtype=np.float32)
        positives = positives[np.isfinite(positives)]
        positives = positives[positives > 0]
        thresholds.append(float(np.quantile(positives, quantile)) if len(positives) else 1.0)
    return np.array(thresholds, dtype=np.float32)


def counts_to_bins(counts, thresholds):
    bins = np.full_like(counts, -1, dtype=np.int64)
    valid = np.isfinite(counts)
    present = valid & (counts > 0)
    bins[present] = 1
    bins[valid & (counts >= thresholds)] = 2
    bins[valid & ~present] = 0
    return bins


def target_count_value(row: dict[str, str], target: str) -> float:
    value = row.get(target)
    if value is None or str(value).strip() == "":
        return math.nan
    try:
        parsed = float(value)
    except ValueError:
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def unpack_batch(batch):
    if len(batch) == 5:
        pixel_values, metadata, ecology, bins, counts = batch
        if metadata.numel() == 0:
            metadata = None
        return pixel_values, metadata, ecology, bins, counts
    if len(batch) == 4:
        pixel_values, metadata, bins, counts = batch
        return pixel_values, metadata, None, bins, counts
    pixel_values, bins, counts = batch
    return pixel_values, None, None, bins, counts


def split_dataset(dataset, val_fraction, test_fraction, seed):
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise SystemExit("--val-fraction and --test-fraction must be non-negative and sum to less than 1.")
    n = len(dataset)
    val_n = max(1, int(n * val_fraction)) if val_fraction > 0 else 0
    test_n = max(1, int(n * test_fraction)) if test_fraction > 0 else 0
    train_n = n - val_n - test_n
    splits = random_split(dataset, [train_n, val_n, test_n], generator=torch.Generator().manual_seed(seed))
    return splits[0], splits[1], splits[2]


def write_hotspot_thresholds(path, target_columns, thresholds, quantile):
    rows = [{"target": target, "positive_count_quantile": quantile, "hotspot_threshold_count": float(threshold)} for target, threshold in zip(target_columns, thresholds)]
    write_csv(path, rows)


def write_split_bin_prevalence(path, rows, target_columns, train_idx, val_idx, test_idx, thresholds):
    out = []
    for split, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        for target_idx, target in enumerate(target_columns):
            counts = np.array([target_count_value(rows[int(idx)], target) for idx in indices], dtype=np.float32)
            bins = counts_to_bins(counts, np.array([thresholds[target_idx]], dtype=np.float32))
            valid = bins >= 0
            valid_bins = bins[valid]
            out.append(
                {
                    "split": split,
                    "target": target,
                    "n": int(len(valid_bins)),
                    "zero_n": int((valid_bins == 0).sum()),
                    "present_n": int((valid_bins > 0).sum()),
                    "hotspot_n": int((valid_bins == 2).sum()),
                    "presence_prevalence": float((valid_bins > 0).mean()) if len(valid_bins) else math.nan,
                    "hotspot_prevalence": float((valid_bins == 2).mean()) if len(valid_bins) else math.nan,
                }
            )
    write_csv(path, out)


def write_prediction_csv(path, subset, rows, target_columns, outputs, bins, counts, args):
    out = []
    for row_i, original_idx in enumerate(subset.indices):
        row = rows[int(original_idx)]
        for target_idx, target in enumerate(target_columns):
            if bins[row_i, target_idx] < 0:
                continue
            if args.model_structure == "hierarchical":
                presence_prob = float(outputs["presence_prob"][row_i, target_idx])
                hotspot_given = float(outputs["hotspot_given_present_prob"][row_i, target_idx])
                class_prob = [1.0 - presence_prob, presence_prob * (1.0 - hotspot_given), presence_prob * hotspot_given]
            else:
                class_prob = [float(x) for x in outputs["class_prob"][row_i, target_idx, :]]
                presence_prob = 1.0 - class_prob[0]
                hotspot_given = class_prob[2] / max(presence_prob, 1e-8)
            out.append(
                {
                    "row_index": int(original_idx),
                    "fish_event_id": row.get("fish_event_id", ""),
                    "tile_path": row.get("tile_path", ""),
                    "tile_date": row.get("tile_date", ""),
                    "fish_time": row.get("fish_time", ""),
                    "target": target,
                    "observed_count": float(counts[row_i, target_idx]),
                    "observed_bin": int(bins[row_i, target_idx]),
                    "predicted_bin": int(np.argmax(class_prob)),
                    "prob_zero": class_prob[0],
                    "prob_present_nonhotspot": class_prob[1],
                    "prob_hotspot": class_prob[2],
                    "prob_presence": presence_prob,
                    "prob_hotspot_given_present": hotspot_given,
                }
            )
    write_csv(path, out)


def save_checkpoint(path, model, args, target_columns, metadata_features, ecology_features, dataset, epoch, val_loss):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "target_columns": target_columns,
            "metadata_features": metadata_features,
            "metadata_mean": dataset.metadata_mean,
            "metadata_std": dataset.metadata_std,
            "metadata_transform": dataset.metadata_transform,
            "ecology_features": ecology_features,
            "ecology_mean": dataset.ecology_mean,
            "ecology_std": dataset.ecology_std,
            "hotspot_thresholds": dataset.hotspot_thresholds,
            "epoch": epoch,
            "val_loss": val_loss,
        },
        path,
    )


def print_epoch_summary(epoch, train_loss, val_loss, val_metrics, test_metrics, stage: str = "joint"):
    val_presence = mean_metric(val_metrics, "presence_auroc")
    val_hotspot = mean_metric(val_metrics, "hotspot_auprc_present_only")
    val_acc = mean_metric(val_metrics, "bin_accuracy")
    msg = (
        f"epoch {epoch:03d} stage={stage} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
        f"val_presence_auroc={format_metric(val_presence)} "
        f"val_hotspot_auprc_present={format_metric(val_hotspot)} "
        f"val_bin_accuracy={format_metric(val_acc)}"
    )
    if test_metrics:
        msg += f" test_presence_auroc={format_metric(mean_metric(test_metrics, 'presence_auroc'))}"
    print(msg, flush=True)


def print_metrics_table(rows, title):
    print(f"\n=== {title} ===", flush=True)
    columns = [
        "target",
        "presence_prevalence",
        "presence_auroc",
        "presence_auprc",
        "hotspot_prevalence_present_only",
        "hotspot_auprc_present_only",
        "bin_accuracy",
    ]
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def print_final_metric_lines(val_metrics, test_metrics):
    for row in val_metrics:
        print_final_metric_line(row)
    for row in test_metrics:
        print_final_metric_line(row)


def print_final_metric_line(row):
    keys = [
        "split",
        "target",
        "presence_prevalence",
        "presence_auroc",
        "presence_auprc",
        "hotspot_prevalence_present_only",
        "hotspot_auprc_present_only",
        "bin_accuracy",
    ]
    parts = ["FINAL_BIN_METRIC"]
    for key in keys:
        parts.append(f"{key}={format_value(row.get(key))}")
    print("\t".join(parts), flush=True)


def init_wandb(args, target_columns, metadata_features, ecology_features, train_n, val_n, test_n):
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        print(f"W&B disabled: wandb import failed: {exc}", flush=True)
        return None

    config = {
        "model_name": args.model_name,
        "backbone_checkpoint": str(args.backbone_checkpoint) if args.backbone_checkpoint else "",
        "feature_mode": args.feature_mode,
        "model_structure": args.model_structure,
        "ordinal_loss": args.ordinal_loss,
        "hotspot_quantile": args.hotspot_quantile,
        "hotspot_loss_weight": args.hotspot_loss_weight,
        "hierarchical_training_mode": args.hierarchical_training_mode,
        "presence_epochs": args.presence_epochs,
        "hotspot_epochs": args.hotspot_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "shared_head_hidden_dim": args.shared_head_hidden_dim,
        "pooling_mode": args.pooling_mode,
        "num_spatial_tokens": args.num_spatial_tokens,
        "head_architecture": args.head_architecture,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "train_backbone": args.train_backbone,
        "metadata_only": args.metadata_only,
        "metadata_hidden_dim": args.metadata_hidden_dim,
        "metadata_embedding_dim": args.metadata_embedding_dim,
        "metadata_features": metadata_features,
        "metadata_feature_count": len(metadata_features),
        "ecology_fusion_mode": args.ecology_fusion_mode,
        "ecology_features": ecology_features,
        "ecology_feature_count": len(ecology_features),
        "ecology_hidden_dim": args.ecology_hidden_dim,
        "ecology_embedding_dim": args.ecology_embedding_dim,
        "target_columns": target_columns,
        "train_rows": train_n,
        "val_rows": val_n,
        "test_rows": test_n,
        "seed": args.seed,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    try:
        run = wandb.init(
            entity=args.wandb_entity,
            project=args.wandb_project,
            name=args.wandb_run_name or None,
            group=args.wandb_group or None,
            tags=args.wandb_tags or None,
            mode=args.wandb_mode,
            config=config,
        )
        print(
            f"W&B enabled: mode={args.wandb_mode} entity={args.wandb_entity} project={args.wandb_project} "
            f"name={run.name if run is not None else '<unknown>'}",
            flush=True,
        )
        return run
    except Exception as exc:
        print(f"W&B disabled: wandb.init failed: {exc}", flush=True)
        return None


def log_wandb_epoch(wandb_run, epoch, train_loss, val_loss, val_metrics, test_metrics, optimizer, stage: str = "joint"):
    if wandb_run is None:
        return
    payload = {
        "epoch": epoch,
        "stage": stage,
        "train/loss": train_loss,
        "val/loss": val_loss,
        "lr": optimizer.param_groups[0]["lr"] if optimizer.param_groups else math.nan,
    }
    add_wandb_metric_block(payload, "val", val_metrics)
    if test_metrics:
        add_wandb_metric_block(payload, "test", test_metrics)
    try:
        wandb_run.log(payload, step=epoch)
    except Exception as exc:
        print(f"W&B warning: run.log failed at epoch {epoch}: {exc}", flush=True)


def add_wandb_metric_block(payload, prefix, metrics):
    for key in (
        "presence_prevalence",
        "presence_auroc",
        "presence_auprc",
        "hotspot_prevalence_present_only",
        "hotspot_auprc_present_only",
        "bin_accuracy",
    ):
        payload[f"{prefix}/mean_{key}"] = mean_metric(metrics, key)


def mean_metric(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) is not None and not math.isnan(float(row[key]))]
    return float(np.mean(values)) if values else math.nan


def mean_or_nan(values):
    return float(np.mean(values)) if len(values) else math.nan


def format_metric(value):
    return "nan" if value is None or math.isnan(float(value)) else f"{float(value):.4f}"


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return format_metric(value)
    return str(value)


def fit_mlp_metadata_transform(rows: list[dict[str, str]], train_idx: list[int], metadata_features: list[str]) -> dict[str, Any]:
    numeric_features = [feature for feature in metadata_features if feature not in CATEGORICAL_METADATA_FEATURES]
    categorical_features = [feature for feature in metadata_features if feature in CATEGORICAL_METADATA_FEATURES]
    numeric_mean = np.zeros(len(numeric_features), dtype=np.float32)
    numeric_std = np.ones(len(numeric_features), dtype=np.float32)
    if numeric_features:
        matrix = np.stack([metadata_vector(rows[int(idx)], numeric_features) for idx in train_idx]).astype(np.float32)
        numeric_mean = matrix.mean(axis=0).astype(np.float32)
        numeric_std = matrix.std(axis=0).astype(np.float32)
        numeric_std = np.where(numeric_std < 1e-6, 1.0, numeric_std).astype(np.float32)

    categorical_categories = {}
    for feature in categorical_features:
        values = sorted({metadata_categorical_value(rows[int(idx)], feature) for idx in train_idx})
        categorical_categories[feature] = values or ["NA"]

    output_names = [f"metadata_{feature}" for feature in numeric_features]
    for feature in categorical_features:
        output_names.extend([f"metadata_{feature}={category}" for category in categorical_categories[feature]])
    return {
        "features": list(metadata_features),
        "numeric_features": numeric_features,
        "numeric_mean": numeric_mean,
        "numeric_std": numeric_std,
        "categorical_features": categorical_features,
        "categorical_categories": categorical_categories,
        "output_names": output_names,
    }


def transformed_metadata_vector(row: dict[str, str], transform: dict[str, Any]) -> np.ndarray:
    blocks = []
    numeric_features = transform["numeric_features"]
    if numeric_features:
        numeric = metadata_vector(row, numeric_features, transform["numeric_mean"], transform["numeric_std"])
        blocks.append(numeric.astype(np.float32))
    for feature in transform["categorical_features"]:
        categories = transform["categorical_categories"][feature]
        value = metadata_categorical_value(row, feature)
        one_hot = np.zeros(len(categories), dtype=np.float32)
        try:
            one_hot[categories.index(value)] = 1.0
        except ValueError:
            pass
        blocks.append(one_hot)
    if not blocks:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(blocks).astype(np.float32)


def metadata_categorical_value(row: dict[str, str], feature: str) -> str:
    value = str(row.get(feature, "") or "").strip()
    return value if value else "NA"


def print_mlp_metadata_transform(transform: dict[str, Any]) -> None:
    numeric_features = transform["numeric_features"]
    numeric_mean = transform["numeric_mean"]
    numeric_std = transform["numeric_std"]
    if numeric_features:
        print_metadata_normalization(numeric_features, numeric_mean, numeric_std)
    for feature in transform["categorical_features"]:
        categories = transform["categorical_categories"][feature]
        print(f"Metadata one-hot: {feature} categories={', '.join(categories)}", flush=True)
    print(f"Metadata expanded dimension: {len(transform['output_names'])}", flush=True)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def resolve_ecology_features(args, rows) -> list[str]:
    if args.ecology_fusion_mode == "none":
        return []
    if args.ecology_features:
        return args.ecology_features
    prefix = args.ecology_feature_prefix
    features = [col for col in rows[0] if col.startswith(prefix)]
    if not features:
        raise SystemExit(
            f"--ecology-fusion-mode {args.ecology_fusion_mode} was requested, "
            f"but no columns start with '{prefix}'."
        )
    return features


def print_ecology_feature_selection(args, ecology_features: list[str]) -> None:
    if args.ecology_fusion_mode == "none":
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


def apply_feature_mode(args) -> None:
    if args.feature_mode == "metadata":
        args.metadata_only = True
        args.include_metadata = True
    elif args.feature_mode == "all":
        args.include_metadata = True
        args.metadata_only = False
    else:
        args.include_metadata = False
        args.metadata_only = False
    if args.ecology_fusion_mode == "metadata":
        args.include_metadata = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--fish-csv", type=Path)
    parser.add_argument("--dataset-type", choices=["auto", "manifest", "gf_maxn", "fwc_fim", "crcp_long"], default="auto")
    parser.add_argument("--tiles-dir", type=Path, action="append")
    parser.add_argument("--matched-manifest-csv", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--target-columns-file", type=Path, help="Newline-delimited target list, useful for combined manifests.")
    parser.add_argument("--top-n-species", type=int, default=10)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--require-finite-sst", action="store_true", help="Drop rows whose tile SST channel contains any NaN/inf values before splitting.")
    parser.add_argument("--sst-channel-index", type=int, default=-1, help="Tile channel index used for SST filtering; default is last channel.")
    parser.add_argument("--feature-mode", choices=["satellite", "metadata", "all"], default="satellite")
    parser.add_argument("--include-metadata", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--metadata-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--metadata-hidden-dim", type=int, default=64)
    parser.add_argument("--metadata-embedding-dim", type=int, default=64)
    parser.add_argument("--ecology-fusion-mode", choices=["none", "metadata", "separate"], default="none", help="Use ecology_pred_* columns as no inputs, appended metadata inputs, or a separate encoded branch.")
    parser.add_argument("--ecology-feature-prefix", default="ecology_pred_")
    parser.add_argument("--ecology-features", nargs="+")
    parser.add_argument("--ecology-selection-csv", type=Path, help="Optional Stage 1 feature-selection report written by apply_granite_edna_ecology_to_fish.py.")
    parser.add_argument("--ecology-hidden-dim", type=int, default=64)
    parser.add_argument("--ecology-embedding-dim", type=int, default=64)
    parser.add_argument("--shared-head-hidden-dim", type=int, default=0)
    parser.add_argument("--pooling-mode", choices=["mean", "cls", "attention", "spatial_tokens"], default="mean")
    parser.add_argument("--num-spatial-tokens", type=int, default=4, help="Number of spatial tokens to flatten when --pooling-mode spatial_tokens.")
    parser.add_argument("--skip-sst-summary", action="store_true")
    parser.add_argument("--event-id-column", default="REFERENCE")
    parser.add_argument("--year-column", default="YEAR")
    parser.add_argument("--month-column", default="MONTH")
    parser.add_argument("--lat-column", default="LAT_DD")
    parser.add_argument("--lon-column", default="LON_DD")
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--max-km", type=float, default=15.0)
    parser.add_argument("--tile-progress-every", type=int, default=100000)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "model_runs" / "granite_bins")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--backbone-checkpoint", type=Path, help="Optional continued-pretraining checkpoint with backbone_merged_state_dict or backbone_state_dict.")
    parser.add_argument("--model-structure", choices=["single", "hierarchical"], default="hierarchical")
    parser.add_argument("--ordinal-loss", choices=["ce", "coral"], default="ce")
    parser.add_argument("--hierarchical-training-mode", choices=["joint", "presence_then_hotspot"], default="joint")
    parser.add_argument("--presence-epochs", type=int, default=0, help="Stage-1 epochs for --hierarchical-training-mode presence_then_hotspot. Defaults to --epochs when 0.")
    parser.add_argument("--hotspot-epochs", type=int, default=0, help="Stage-2 epochs for --hierarchical-training-mode presence_then_hotspot. Defaults to --epochs when 0.")
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--hotspot-loss-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--head-architecture", choices=["original", "small", "linear"], default="original")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--train-backbone", action="store_true")
    parser.add_argument("--save-artifacts", action="store_true", help="Write checkpoints, CSV metrics, predictions, and threshold tables.")
    parser.add_argument("--wandb", action="store_true", help="Log epoch metrics to Weights & Biases. If import/init fails, training continues without W&B.")
    parser.add_argument("--wandb-entity", default="parkmhelen-national-oceanic-and-atmospheric-administration")
    parser.add_argument("--wandb-project", default="granite-fish-bins")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default=os.environ.get("WANDB_MODE", "offline"))
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-group", default="")
    parser.add_argument("--wandb-tags", nargs="+")
    return parser.parse_args()


if __name__ == "__main__":
    main()
