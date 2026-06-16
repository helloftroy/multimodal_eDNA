#!/usr/bin/env python3
"""Train a two-stage Granite fish model: presence plus abundance-if-present."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        DEFAULT_MANIFEST,
        DEFAULT_METADATA_FEATURES,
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
    from train_granite_fish_classifier import auprc, auroc, safe_div, sigmoid_np
except ModuleNotFoundError:
    from fish.train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        DEFAULT_MANIFEST,
        DEFAULT_METADATA_FEATURES,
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
    from fish.train_granite_fish_classifier import auprc, auroc, safe_div, sigmoid_np


class FishTwoStageDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        target_columns: list[str],
        nan_fill_value: float,
        metadata_features: list[str] | None = None,
        metadata_only: bool = False,
    ) -> None:
        self.rows = rows
        self.target_columns = target_columns
        self.nan_fill_value = nan_fill_value
        self.metadata_features = metadata_features or []
        self.metadata_only = metadata_only
        self.metadata_mean: np.ndarray | None = None
        self.metadata_std: np.ndarray | None = None
        if not rows:
            raise ValueError("No matched rows found for training.")
        if self.metadata_only and not self.metadata_features:
            raise ValueError("--metadata-only requires metadata features. Use --include-metadata or omit both flags.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        counts = np.array([float(row[col] or 0.0) for col in self.target_columns], dtype=np.float32)
        presence = (counts > 0.0).astype(np.float32)
        log_abundance = np.log1p(np.maximum(counts, 0.0)).astype(np.float32)
        if self.metadata_only:
            metadata = metadata_vector(row, self.metadata_features, self.metadata_mean, self.metadata_std)
            return torch.zeros(1, dtype=torch.float32), torch.from_numpy(metadata), torch.from_numpy(presence), torch.from_numpy(log_abundance)
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        data = np.nan_to_num(data, nan=self.nan_fill_value, posinf=self.nan_fill_value, neginf=self.nan_fill_value)
        if self.metadata_features:
            metadata = metadata_vector(row, self.metadata_features, self.metadata_mean, self.metadata_std)
            return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(presence), torch.from_numpy(log_abundance)
        return torch.from_numpy(data), torch.from_numpy(presence), torch.from_numpy(log_abundance)

    def set_metadata_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.metadata_mean = mean.astype(np.float32)
        self.metadata_std = std.astype(np.float32)


class GraniteFishTwoStage(nn.Module):
    def __init__(
        self,
        model_name: str,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
        local_files_only: bool = False,
        metadata_dim: int = 0,
        metadata_hidden_dim: int = 64,
        metadata_embedding_dim: int = 64,
        metadata_only: bool = False,
        shared_head_hidden_dim: int = 0,
    ) -> None:
        super().__init__()
        self.metadata_only = metadata_only
        self.backbone = None
        if not self.metadata_only:
            self.backbone, load_summary = build_granite_backbone(model_name, local_files_only)
            print(load_summary, flush=True)
            if freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False

        self.metadata_encoder = None
        head_input_dim = 0 if self.metadata_only else BACKBONE_EMBED_DIM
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
        if self.metadata_only and self.metadata_encoder is None:
            raise ValueError("Metadata-only model requires metadata_dim > 0.")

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

        def make_head():
            return nn.Sequential(
                nn.LayerNorm(head_dim),
                nn.Linear(head_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, out_dim),
            )

        self.presence_head = make_head()
        self.abundance_head = make_head()

    def forward(self, pixel_values: torch.Tensor, metadata: torch.Tensor | None = None):
        if self.metadata_only:
            if metadata is None:
                raise ValueError("Metadata branch is enabled but no metadata tensor was provided.")
            pooled = self.metadata_encoder(metadata)
        else:
            outputs = call_backbone_encoder(self.backbone, pixel_values)
            pooled = pool_encoder_outputs(outputs)
            if self.metadata_encoder is not None:
                if metadata is None:
                    raise ValueError("Metadata branch is enabled but no metadata tensor was provided.")
                pooled = torch.cat([pooled, self.metadata_encoder(metadata)], dim=1)
        if self.shared_head is not None:
            pooled = self.shared_head(pooled)
        return self.presence_head(pooled), self.abundance_head(pooled)


def main() -> None:
    args = parse_args()
    if args.abundance_loss_weight_grid:
        run_abundance_weight_grid(args)
        return
    train_model(args, args.abundance_loss_weight, args.out_dir)


def run_abundance_weight_grid(args) -> None:
    base_out_dir = args.out_dir
    base_out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    print(f"Running abundance loss weight grid: {', '.join(format_metric(v) for v in args.abundance_loss_weight_grid)}", flush=True)
    for abundance_weight in args.abundance_loss_weight_grid:
        lambda_label = format_lambda_label(abundance_weight)
        lambda_out_dir = base_out_dir / f"lambda_{lambda_label}"
        print(f"Starting abundance loss weight lambda={format_metric(abundance_weight)}; output dir={lambda_out_dir}", flush=True)
        summary = train_model(args, abundance_weight, lambda_out_dir)
        summary_rows.append({"abundance_loss_weight": abundance_weight, "out_dir": str(lambda_out_dir), **summary})
    write_metrics_csv(base_out_dir / "abundance_loss_weight_grid_summary.csv", summary_rows)
    print_abundance_weight_grid_summary(summary_rows)


def train_model(args, abundance_weight: float, out_dir: Path) -> dict[str, object]:
    args.abundance_loss_weight = abundance_weight
    args.out_dir = out_dir
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rows, target_columns = load_training_rows(args)
    if args.prepare_only:
        print("Prepared training rows; exiting before model training because --prepare-only was set.")
        return

    if args.metadata_only:
        args.include_metadata = True
    if args.abundance_loss_weight_grid and args.shared_head_hidden_dim <= 0 and not args.train_backbone:
        args.shared_head_hidden_dim = args.hidden_dim
        print(
            f"Abundance loss weight grid enabled shared two-stage trunk with hidden_dim={args.shared_head_hidden_dim}.",
            flush=True,
        )
    run_threshold_optimization = args.optimize_thresholds and not args.skip_threshold_optimization
    report_threshold_grid = args.report_threshold_grid or bool(args.abundance_loss_weight_grid)

    print(
        "Training one multi-target two-stage model with "
        f"presence_logits shape [batch, {len(target_columns)}] and "
        f"abundance_preds shape [batch, {len(target_columns)}].",
        flush=True,
    )
    if args.metadata_only:
        print("Metadata-only mode enabled: skipping Granite backbone and tile tensors during training.", flush=True)
    if run_threshold_optimization:
        print("Threshold optimization enabled: validation F1 thresholds will be swept and applied to the test set.", flush=True)
    if report_threshold_grid:
        print("Threshold-grid reporting enabled: classification and abundance metrics will be reported at every threshold.", flush=True)
    metadata_features = resolve_metadata_features(args, rows)
    if metadata_features:
        print(f"Metadata branch enabled with {len(metadata_features)} features: {', '.join(metadata_features)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = FishTwoStageDataset(rows, target_columns, args.nan_fill_value, metadata_features, metadata_only=args.metadata_only)
    train_ds, val_ds, test_ds = split_dataset(dataset, args.val_fraction, args.test_fraction, args.seed)
    if metadata_features:
        metadata_mean, metadata_std = compute_metadata_normalization(rows, train_ds.indices, metadata_features)
        dataset.set_metadata_normalization(metadata_mean, metadata_std)
        print_metadata_normalization(metadata_features, metadata_mean, metadata_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers) if test_ds is not None else None
    print(f"Split sizes: train={len(train_ds)} validation={len(val_ds)} test={len(test_ds) if test_ds is not None else 0}", flush=True)
    print_split_audit(rows, target_columns, train_ds, val_ds, test_ds, args.out_dir)

    model = GraniteFishTwoStage(
        model_name=args.model_name,
        out_dim=len(target_columns),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_backbone=not args.train_backbone,
        local_files_only=args.local_files_only,
        metadata_dim=len(metadata_features),
        metadata_hidden_dim=args.metadata_hidden_dim,
        metadata_embedding_dim=args.metadata_embedding_dim,
        metadata_only=args.metadata_only,
        shared_head_hidden_dim=args.shared_head_hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    bce_loss = nn.BCEWithLogitsLoss()
    huber_loss = nn.SmoothL1Loss(reduction="none")

    best_val = math.inf
    metrics_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    threshold_grid_rows: list[dict[str, object]] = []
    best_summary: dict[str, object] = {}
    last_val_metrics = []
    last_test_metrics = []
    last_bce_rows = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_cls, train_abund = run_epoch(model, train_loader, bce_loss, huber_loss, optimizer, device, args.abundance_loss_weight)
        val = evaluate(model, val_loader, bce_loss, huber_loss, device, args.abundance_loss_weight)
        val_loss, val_cls_loss, val_abund_loss, logits, log_abund_pred, presence, log_abund_true = val
        probs = sigmoid_np(logits)
        epoch_metrics = two_stage_metrics(presence, probs, log_abund_true, log_abund_pred, target_columns, epoch, split="val")
        last_val_metrics = epoch_metrics
        metrics_rows.extend(epoch_metrics)
        epoch_bce_rows = per_target_bce_rows(logits, presence, target_columns, epoch, split="validation")
        val_thresholds = []
        epoch_threshold_rows = []
        if run_threshold_optimization:
            val_thresholds = optimize_thresholds_by_f1(presence, probs, log_abund_true, log_abund_pred, target_columns, epoch)
            epoch_threshold_rows = [{**row, "epoch": epoch, "split": "val"} for row in val_thresholds]

        test_metrics = []
        test_threshold_metrics = []
        if test_loader is not None:
            test = evaluate(model, test_loader, bce_loss, huber_loss, device, args.abundance_loss_weight)
            _, _, _, test_logits, test_log_pred, test_presence, test_log_true = test
            test_probs = sigmoid_np(test_logits)
            test_metrics = two_stage_metrics(test_presence, test_probs, test_log_true, test_log_pred, target_columns, epoch, split="test")
            last_test_metrics = test_metrics
            metrics_rows.extend(test_metrics)
            epoch_bce_rows.extend(per_target_bce_rows(test_logits, test_presence, target_columns, epoch, split="test"))
            if run_threshold_optimization:
                thresholds_by_target = {row["target"]: float(row["threshold"]) for row in val_thresholds}
                test_threshold_metrics = threshold_metrics_at_targets(
                    test_presence,
                    test_probs,
                    test_log_true,
                    test_log_pred,
                    thresholds_by_target,
                    target_columns,
                    epoch,
                    split="test",
                )
                epoch_threshold_rows.extend(test_threshold_metrics)
            write_prediction_csv(args.out_dir / "test_two_stage_predictions_last.csv", test_ds, rows, target_columns, test_presence, test_probs, test_log_true, test_log_pred)

        threshold_rows.extend(epoch_threshold_rows)
        epoch_threshold_grid_rows = []
        if report_threshold_grid:
            epoch_threshold_grid_rows.extend(threshold_metrics_grid(presence, probs, log_abund_true, log_abund_pred, target_columns, epoch, split="val"))
            if test_loader is not None:
                epoch_threshold_grid_rows.extend(threshold_metrics_grid(test_presence, test_probs, test_log_true, test_log_pred, target_columns, epoch, split="test"))
            threshold_grid_rows.extend(epoch_threshold_grid_rows)
        mean_auc = mean_metric(epoch_metrics, "auroc")
        mean_auprc = mean_metric(epoch_metrics, "auprc")
        mean_r2_pos = mean_metric(epoch_metrics, "r2_log_positive")
        mean_rmse_pos = mean_metric(epoch_metrics, "rmse_log_positive")
        mean_expected_rmse = mean_metric(epoch_metrics, "rmse_raw_expected_overall")
        mean_expected_mae = mean_metric(epoch_metrics, "mae_raw_expected_overall")
        message = (
            f"epoch {epoch:03d} train_loss={train_loss:.5f} train_cls={train_cls:.5f} train_abund={train_abund:.5f} "
            f"val_loss={val_loss:.5f} val_cls={val_cls_loss:.5f} val_abund={val_abund_loss:.5f} "
            f"val_auroc={format_metric(mean_auc)} val_auprc={format_metric(mean_auprc)} "
            f"val_r2_log_pos={format_metric(mean_r2_pos)} val_rmse_log_pos={format_metric(mean_rmse_pos)} "
            f"val_rmse_raw_expected={format_metric(mean_expected_rmse)} val_mae_raw_expected={format_metric(mean_expected_mae)}"
        )
        if run_threshold_optimization:
            mean_test_f1 = mean_metric(test_threshold_metrics, "f1") if test_threshold_metrics else math.nan
            mean_test_precision = mean_metric(test_threshold_metrics, "precision") if test_threshold_metrics else math.nan
            mean_test_recall = mean_metric(test_threshold_metrics, "recall") if test_threshold_metrics else math.nan
            mean_test_accuracy = mean_metric(test_threshold_metrics, "accuracy") if test_threshold_metrics else math.nan
            message += (
                f" test_f1_opt={format_metric(mean_test_f1)} test_precision_opt={format_metric(mean_test_precision)} "
                f"test_recall_opt={format_metric(mean_test_recall)} test_accuracy_opt={format_metric(mean_test_accuracy)}"
            )
        print(message, flush=True)
        write_metrics_csv(args.out_dir / "two_stage_metrics_by_epoch.csv", metrics_rows)
        write_metrics_csv(args.out_dir / "validation_two_stage_metrics_by_epoch.csv", [row for row in metrics_rows if row.get("split") == "val"])
        if run_threshold_optimization:
            write_metrics_csv(args.out_dir / "two_stage_threshold_metrics_by_epoch.csv", threshold_rows)
            write_metrics_csv(args.out_dir / "validation_thresholds_best_f1_last.csv", epoch_threshold_rows[: len(val_thresholds)])
            if test_threshold_metrics:
                write_metrics_csv(args.out_dir / "test_threshold_metrics_last.csv", test_threshold_metrics)
        if report_threshold_grid:
            write_metrics_csv(args.out_dir / "two_stage_threshold_grid_metrics_by_epoch.csv", threshold_grid_rows)
            write_metrics_csv(args.out_dir / "threshold_grid_metrics_last.csv", epoch_threshold_grid_rows)
        write_prediction_csv(args.out_dir / "validation_two_stage_predictions_last.csv", val_ds, rows, target_columns, presence, probs, log_abund_true, log_abund_pred)

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, args, args.out_dir / "best_fish_two_stage.pt", val_loss, epoch, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
            print_metrics_table(epoch_metrics, title=f"Best validation two-stage metrics at epoch {epoch:03d}")
            if run_threshold_optimization:
                print_threshold_table(val_thresholds, title=f"Best validation F1 thresholds at epoch {epoch:03d}")
                if test_threshold_metrics:
                    print_threshold_table(test_threshold_metrics, title=f"Test classification metrics using validation-optimized thresholds at epoch {epoch:03d}")
            write_prediction_csv(args.out_dir / "validation_two_stage_predictions_best.csv", val_ds, rows, target_columns, presence, probs, log_abund_true, log_abund_pred)
            if run_threshold_optimization:
                write_metrics_csv(args.out_dir / "validation_thresholds_best_f1_best.csv", val_thresholds)
            if test_threshold_metrics:
                write_metrics_csv(args.out_dir / "test_threshold_metrics_best.csv", test_threshold_metrics)
                write_prediction_csv(args.out_dir / "test_two_stage_predictions_best.csv", test_ds, rows, target_columns, test_presence, test_probs, test_log_true, test_log_pred)
            if report_threshold_grid:
                write_metrics_csv(args.out_dir / "threshold_grid_metrics_best.csv", epoch_threshold_grid_rows)
            best_summary = summarize_epoch_metrics(epoch_metrics, test_metrics, best_val, epoch)

        if epoch == args.epochs:
            print_metrics_table(epoch_metrics, title=f"Final validation two-stage metrics at epoch {epoch:03d}")
            if run_threshold_optimization:
                print_threshold_table(val_thresholds, title=f"Final validation F1 thresholds at epoch {epoch:03d}")
                if test_threshold_metrics:
                    print_threshold_table(test_threshold_metrics, title=f"Final test classification metrics using validation-optimized thresholds at epoch {epoch:03d}")
            if report_threshold_grid:
                print_threshold_table(
                    [row for row in epoch_threshold_grid_rows if row.get("split") == "val"],
                    title=f"Final validation threshold-grid metrics at epoch {epoch:03d}",
                )
                if test_loader is not None:
                    print_threshold_table(
                        [row for row in epoch_threshold_grid_rows if row.get("split") == "test"],
                        title=f"Final test threshold-grid metrics at epoch {epoch:03d}",
                    )
            last_bce_rows = epoch_bce_rows
            write_metrics_csv(args.out_dir / "per_species_bce_loss_final.csv", last_bce_rows)

    save_checkpoint(model, args, args.out_dir / "last_fish_two_stage.pt", best_val, args.epochs, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
    print(f"Best validation loss: {best_val:.5f}")
    print(f"Checkpoints: {args.out_dir}")
    print_final_bce_line(last_bce_rows)
    return best_summary or summarize_epoch_metrics(last_val_metrics, last_test_metrics, best_val, args.epochs)


def run_epoch(model, loader, bce_loss, huber_loss, optimizer, device, abundance_weight: float):
    model.train()
    total = total_cls = total_abund = 0.0
    total_n = 0
    for batch in loader:
        pixel_values, metadata, presence, log_abund = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        presence = presence.to(device, non_blocking=True)
        log_abund = log_abund.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits, log_pred = model(pixel_values, metadata)
        cls = bce_loss(logits, presence)
        abund = positive_huber_loss(huber_loss, log_pred, log_abund, presence)
        loss = cls + abundance_weight * abund
        loss.backward()
        optimizer.step()
        n = pixel_values.size(0)
        total += float(loss.detach()) * n
        total_cls += float(cls.detach()) * n
        total_abund += float(abund.detach()) * n
        total_n += n
    return total / max(total_n, 1), total_cls / max(total_n, 1), total_abund / max(total_n, 1)


@torch.no_grad()
def evaluate(model, loader, bce_loss, huber_loss, device, abundance_weight: float):
    model.eval()
    total = total_cls = total_abund = 0.0
    total_n = 0
    logits_batches = []
    pred_batches = []
    presence_batches = []
    abund_batches = []
    for batch in loader:
        pixel_values, metadata, presence, log_abund = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        presence = presence.to(device, non_blocking=True)
        log_abund = log_abund.to(device, non_blocking=True)
        logits, log_pred = model(pixel_values, metadata)
        cls = bce_loss(logits, presence)
        abund = positive_huber_loss(huber_loss, log_pred, log_abund, presence)
        loss = cls + abundance_weight * abund
        n = pixel_values.size(0)
        total += float(loss) * n
        total_cls += float(cls) * n
        total_abund += float(abund) * n
        total_n += n
        logits_batches.append(logits.cpu().numpy())
        pred_batches.append(log_pred.cpu().numpy())
        presence_batches.append(presence.cpu().numpy())
        abund_batches.append(log_abund.cpu().numpy())
    return (
        total / max(total_n, 1),
        total_cls / max(total_n, 1),
        total_abund / max(total_n, 1),
        np.concatenate(logits_batches, axis=0),
        np.concatenate(pred_batches, axis=0),
        np.concatenate(presence_batches, axis=0),
        np.concatenate(abund_batches, axis=0),
    )


def positive_huber_loss(huber_loss, pred, target, presence):
    losses = huber_loss(pred, target)
    positive = presence > 0.5
    if not positive.any():
        return losses.sum() * 0.0
    return losses[positive].mean()


def unpack_batch(batch):
    if len(batch) == 4:
        pixel_values, metadata, presence, log_abund = batch
        return pixel_values, metadata, presence, log_abund
    pixel_values, presence, log_abund = batch
    return pixel_values, None, presence, log_abund


def two_stage_metrics(presence, probs, log_true, log_pred, target_columns, epoch, split):
    rows = []
    for idx, target in enumerate(target_columns):
        y_true = presence[:, idx].astype(np.int32)
        y_prob = probs[:, idx]
        positive = y_true == 1
        residual = log_pred[positive, idx] - log_true[positive, idx]
        observed_raw = np.expm1(log_true[:, idx])
        predicted_raw_positive = np.maximum(0.0, np.expm1(log_pred[:, idx]))
        expected_raw = y_prob * predicted_raw_positive
        expected_residual = expected_raw - observed_raw
        ss_res = float(np.sum(residual ** 2)) if len(residual) else math.nan
        ss_tot = float(np.sum((log_true[positive, idx] - np.mean(log_true[positive, idx])) ** 2)) if len(residual) else math.nan
        r2_log_positive = math.nan if not len(residual) or ss_tot == 0.0 else 1.0 - ss_res / ss_tot
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "target": target,
                "n": int(len(y_true)),
                "positive_n": int(positive.sum()),
                "prevalence": float(y_true.mean()) if len(y_true) else math.nan,
                "auroc": auroc(y_true, y_prob),
                "auprc": auprc(y_true, y_prob),
                "r2_log_positive": r2_log_positive,
                "rmse_log_positive": float(np.sqrt(np.mean(residual ** 2))) if len(residual) else math.nan,
                "mae_log_positive": float(np.mean(np.abs(residual))) if len(residual) else math.nan,
                "rmse_raw_expected_overall": float(np.sqrt(np.mean(expected_residual ** 2))) if len(expected_residual) else math.nan,
                "mae_raw_expected_overall": float(np.mean(np.abs(expected_residual))) if len(expected_residual) else math.nan,
                "mean_observed_log_positive": float(np.mean(log_true[positive, idx])) if positive.any() else math.nan,
                "mean_predicted_log_positive": float(np.mean(log_pred[positive, idx])) if positive.any() else math.nan,
                "mean_observed_raw_overall": float(np.mean(observed_raw)) if len(observed_raw) else math.nan,
                "mean_expected_raw_overall": float(np.mean(expected_raw)) if len(expected_raw) else math.nan,
            }
        )
    return rows


def per_target_bce_rows(logits, presence, target_columns, epoch, split):
    losses = binary_cross_entropy_with_logits_np(logits, presence)
    rows = []
    for idx, target in enumerate(target_columns):
        y_true = presence[:, idx].astype(np.float32)
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "target": target,
                "n": int(len(y_true)),
                "positive_n": int(y_true.sum()),
                "prevalence": float(y_true.mean()) if len(y_true) else math.nan,
                "bce_loss": float(np.mean(losses[:, idx])) if len(y_true) else math.nan,
            }
        )
    return rows


def binary_cross_entropy_with_logits_np(logits, targets):
    logits = logits.astype(np.float64)
    targets = targets.astype(np.float64)
    return np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))


def threshold_grid():
    thresholds = [0.01]
    thresholds.extend(float(x) for x in np.arange(0.05, 0.6001, 0.05))
    thresholds.extend([0.70, 0.80, 0.90, 0.99])
    return sorted({round(value, 2) for value in thresholds if 0.0 < value < 1.0})


def optimize_thresholds_by_f1(presence, probs, log_true, log_pred, target_columns, epoch):
    rows = []
    grid = threshold_grid()
    for idx, target in enumerate(target_columns):
        y_true = presence[:, idx].astype(np.int32)
        y_prob = probs[:, idx]
        best_row = None
        best_key = None
        for threshold in grid:
            row = binary_metrics_at_threshold(y_true, y_prob, threshold)
            row.update(abundance_metrics_at_threshold(presence[:, idx], y_prob, log_true[:, idx], log_pred[:, idx], threshold))
            row["threshold"] = threshold
            key = (
                finite_or_negative(row["f1"]),
                finite_or_negative(row["recall"]),
                finite_or_negative(row["precision"]),
                -threshold,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_row = row
        assert best_row is not None
        rows.append(
            {
                "epoch": epoch,
                "split": "val",
                "target": target,
                **best_row,
            }
        )
    return rows


def threshold_metrics_grid(presence, probs, log_true, log_pred, target_columns, epoch, split):
    rows = []
    for threshold in threshold_grid():
        thresholds_by_target = {target: threshold for target in target_columns}
        rows.extend(threshold_metrics_at_targets(presence, probs, log_true, log_pred, thresholds_by_target, target_columns, epoch, split))
    return rows


def threshold_metrics_at_targets(presence, probs, log_true, log_pred, thresholds_by_target, target_columns, epoch, split):
    rows = []
    for idx, target in enumerate(target_columns):
        threshold = float(thresholds_by_target[target])
        row = binary_metrics_at_threshold(presence[:, idx].astype(np.int32), probs[:, idx], threshold)
        row.update(abundance_metrics_at_threshold(presence[:, idx], probs[:, idx], log_true[:, idx], log_pred[:, idx], threshold))
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "target": target,
                "threshold": threshold,
                **row,
            }
        )
    return rows


def abundance_metrics_at_threshold(presence, y_prob, log_true, log_pred, threshold):
    y_true = presence.astype(np.int32)
    positive = y_true == 1
    observed_raw = np.expm1(log_true)
    predicted_raw_positive = np.maximum(0.0, np.expm1(log_pred))
    expected_raw = y_prob * predicted_raw_positive
    gated_raw = (y_prob >= threshold).astype(np.float32) * predicted_raw_positive
    expected_residual = expected_raw - observed_raw
    gated_residual = gated_raw - observed_raw
    positive_residual = log_pred[positive] - log_true[positive]
    ss_res = float(np.sum(positive_residual ** 2)) if len(positive_residual) else math.nan
    ss_tot = float(np.sum((log_true[positive] - np.mean(log_true[positive])) ** 2)) if len(positive_residual) else math.nan
    return {
        "auroc": auroc(y_true, y_prob),
        "auprc": auprc(y_true, y_prob),
        "r2_log_positive": math.nan if not len(positive_residual) or ss_tot == 0.0 else 1.0 - ss_res / ss_tot,
        "rmse_log_positive": float(np.sqrt(np.mean(positive_residual ** 2))) if len(positive_residual) else math.nan,
        "mae_log_positive": float(np.mean(np.abs(positive_residual))) if len(positive_residual) else math.nan,
        "rmse_raw_expected_overall": float(np.sqrt(np.mean(expected_residual ** 2))) if len(expected_residual) else math.nan,
        "mae_raw_expected_overall": float(np.mean(np.abs(expected_residual))) if len(expected_residual) else math.nan,
        "rmse_raw_thresholded_overall": float(np.sqrt(np.mean(gated_residual ** 2))) if len(gated_residual) else math.nan,
        "mae_raw_thresholded_overall": float(np.mean(np.abs(gated_residual))) if len(gated_residual) else math.nan,
        "mean_observed_raw_overall": float(np.mean(observed_raw)) if len(observed_raw) else math.nan,
        "mean_expected_raw_overall": float(np.mean(expected_raw)) if len(expected_raw) else math.nan,
        "mean_thresholded_raw_overall": float(np.mean(gated_raw)) if len(gated_raw) else math.nan,
    }


def binary_metrics_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return {
        "n": int(len(y_true)),
        "positive_n": int(y_true.sum()),
        "prevalence": float(y_true.mean()) if len(y_true) else math.nan,
        "accuracy": safe_div(tp + tn, len(y_true)),
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2.0 * precision * recall, precision + recall) if math.isfinite(precision) and math.isfinite(recall) else math.nan,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def finite_or_negative(value):
    return float(value) if math.isfinite(float(value)) else -math.inf


def mean_metric(metrics, metric):
    values = [float(row[metric]) for row in metrics if math.isfinite(float(row[metric]))]
    return float(np.mean(values)) if values else math.nan


def format_metric(value):
    return "nan" if not math.isfinite(value) else f"{value:.4f}"


def print_metrics_table(metrics, title):
    print(title, flush=True)
    print("target,n,positive_n,prevalence,auroc,auprc,r2_log_positive,rmse_log_positive,mae_log_positive,rmse_raw_expected_overall,mae_raw_expected_overall,mean_observed_log_positive,mean_predicted_log_positive,mean_observed_raw_overall,mean_expected_raw_overall", flush=True)
    for row in metrics:
        print(
            f"{row['target']},{row['n']},{row['positive_n']},{format_metric(float(row['prevalence']))},"
            f"{format_metric(float(row['auroc']))},{format_metric(float(row['auprc']))},"
            f"{format_metric(float(row['r2_log_positive']))},"
            f"{format_metric(float(row['rmse_log_positive']))},{format_metric(float(row['mae_log_positive']))},"
            f"{format_metric(float(row['rmse_raw_expected_overall']))},{format_metric(float(row['mae_raw_expected_overall']))},"
            f"{format_metric(float(row['mean_observed_log_positive']))},{format_metric(float(row['mean_predicted_log_positive']))},"
            f"{format_metric(float(row['mean_observed_raw_overall']))},{format_metric(float(row['mean_expected_raw_overall']))}",
            flush=True,
        )


def print_threshold_table(metrics, title):
    print(title, flush=True)
    print("target,threshold,n,positive_n,prevalence,auroc,auprc,accuracy,precision,recall,f1,r2_log_positive,rmse_log_positive,mae_log_positive,rmse_raw_expected_overall,mae_raw_expected_overall,rmse_raw_thresholded_overall,mae_raw_thresholded_overall,tp,tn,fp,fn", flush=True)
    for row in metrics:
        print(
            f"{row['target']},{format_metric(float(row['threshold']))},{row['n']},{row['positive_n']},"
            f"{format_metric(float(row['prevalence']))},{format_metric(float(row['auroc']))},{format_metric(float(row['auprc']))},"
            f"{format_metric(float(row['accuracy']))},"
            f"{format_metric(float(row['precision']))},{format_metric(float(row['recall']))},"
            f"{format_metric(float(row['f1']))},{format_metric(float(row['r2_log_positive']))},"
            f"{format_metric(float(row['rmse_log_positive']))},{format_metric(float(row['mae_log_positive']))},"
            f"{format_metric(float(row['rmse_raw_expected_overall']))},{format_metric(float(row['mae_raw_expected_overall']))},"
            f"{format_metric(float(row['rmse_raw_thresholded_overall']))},{format_metric(float(row['mae_raw_thresholded_overall']))},"
            f"{row['tp']},{row['tn']},{row['fp']},{row['fn']}",
            flush=True,
        )


def print_final_bce_line(rows):
    if not rows:
        print("FINAL_PER_SPECIES_BCE none", flush=True)
        return
    parts = []
    for row in rows:
        parts.append(f"{row['split']}:{row['target']}={format_metric(float(row['bce_loss']))}")
    print("FINAL_PER_SPECIES_BCE " + " ".join(parts), flush=True)


def write_metrics_csv(path, metrics):
    if not metrics:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def write_prediction_csv(path, val_ds, source_rows, target_columns, presence, probs, log_true, log_pred):
    indices = list(getattr(val_ds, "indices", range(len(presence))))
    fieldnames = ["row_index", "fish_event_id", "tile_path", "tile_date", "fish_time", "target", "observed_presence", "predicted_probability", "observed_log_abundance", "predicted_log_abundance_positive_head", "observed_raw_count", "predicted_raw_abundance_positive_head", "expected_raw_abundance_probability_times_positive_head"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for out_i, row_index in enumerate(indices):
            source = source_rows[int(row_index)]
            for target_i, target in enumerate(target_columns):
                prob = float(probs[out_i, target_i])
                pred_raw = float(max(0.0, np.expm1(log_pred[out_i, target_i])))
                writer.writerow(
                    {
                        "row_index": int(row_index),
                        "fish_event_id": source.get("fish_event_id", ""),
                        "tile_path": source.get("tile_path", ""),
                        "tile_date": source.get("tile_date", ""),
                        "fish_time": source.get("fish_time", ""),
                        "target": target,
                        "observed_presence": int(presence[out_i, target_i]),
                        "predicted_probability": prob,
                        "observed_log_abundance": float(log_true[out_i, target_i]),
                        "predicted_log_abundance_positive_head": float(log_pred[out_i, target_i]),
                        "observed_raw_count": float(np.expm1(log_true[out_i, target_i])),
                        "predicted_raw_abundance_positive_head": pred_raw,
                        "expected_raw_abundance_probability_times_positive_head": prob * pred_raw,
                    }
                )


def print_split_audit(rows, target_columns, train_ds, val_ds, test_ds, out_dir):
    split_rows = []
    for split_name, subset in (("train", train_ds), ("validation", val_ds), ("test", test_ds)):
        if subset is None:
            continue
        indices = [int(idx) for idx in getattr(subset, "indices", [])]
        fingerprint = split_fingerprint(rows, indices, target_columns)
        print(f"Split audit: {split_name} n={len(indices)} fingerprint={fingerprint}", flush=True)
        for target in target_columns:
            values = [float(rows[idx].get(target, "0") or 0.0) for idx in indices]
            positive_n = sum(1 for value in values if value > 0.0)
            prevalence = positive_n / len(values) if values else math.nan
            row = {
                "split": split_name,
                "target": target,
                "n": len(values),
                "positive_n": positive_n,
                "prevalence": prevalence,
            }
            split_rows.append(row)
            print(
                f"Split prevalence: split={split_name} target={target} n={len(values)} "
                f"positive_n={positive_n} prevalence={format_metric(prevalence)}",
                flush=True,
            )
    write_metrics_csv(out_dir / "split_prevalence.csv", split_rows)


def split_fingerprint(rows, indices, target_columns):
    digest = hashlib.sha256()
    for idx in indices:
        row = rows[idx]
        parts = [
            str(idx),
            row.get("fish_event_id", ""),
            row.get("tile_path", ""),
            row.get("fish_time", ""),
        ]
        parts.extend(row.get(target, "") for target in target_columns)
        digest.update("\t".join(parts).encode("utf-8", errors="replace"))
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def summarize_epoch_metrics(val_metrics, test_metrics, best_val_loss, epoch):
    rows = test_metrics or val_metrics
    split = "test" if test_metrics else "val"
    return {
        "best_epoch": epoch,
        "best_val_loss": best_val_loss,
        "summary_split": split,
        "mean_auroc": mean_metric(rows, "auroc"),
        "mean_auprc": mean_metric(rows, "auprc"),
        "mean_r2_log_positive": mean_metric(rows, "r2_log_positive"),
        "mean_rmse_log_positive": mean_metric(rows, "rmse_log_positive"),
        "mean_mae_log_positive": mean_metric(rows, "mae_log_positive"),
        "mean_rmse_raw_expected_overall": mean_metric(rows, "rmse_raw_expected_overall"),
        "mean_mae_raw_expected_overall": mean_metric(rows, "mae_raw_expected_overall"),
    }


def print_abundance_weight_grid_summary(rows):
    print("Abundance loss weight grid summary", flush=True)
    print(
        "abundance_loss_weight,out_dir,best_epoch,best_val_loss,summary_split,mean_auroc,mean_auprc,mean_r2_log_positive,mean_rmse_raw_expected_overall,mean_mae_raw_expected_overall",
        flush=True,
    )
    for row in rows:
        print(
            f"{format_metric(float(row['abundance_loss_weight']))},{row['out_dir']},{row['best_epoch']},"
            f"{format_metric(float(row['best_val_loss']))},{row['summary_split']},"
            f"{format_metric(float(row['mean_auroc']))},{format_metric(float(row['mean_auprc']))},"
            f"{format_metric(float(row['mean_r2_log_positive']))},"
            f"{format_metric(float(row['mean_rmse_raw_expected_overall']))},"
            f"{format_metric(float(row['mean_mae_raw_expected_overall']))}",
            flush=True,
        )


def format_lambda_label(value):
    return f"{value:g}".replace(".", "p").replace("-", "neg")


def split_dataset(dataset, val_fraction, test_fraction, seed):
    if val_fraction < 0.0 or test_fraction < 0.0 or val_fraction + test_fraction >= 1.0:
        raise ValueError("--val-fraction and --test-fraction must be non-negative and sum to less than 1.")
    val_n = max(1, int(len(dataset) * val_fraction)) if val_fraction > 0 else 0
    test_n = max(1, int(len(dataset) * test_fraction)) if test_fraction > 0 else 0
    train_n = len(dataset) - val_n - test_n
    if train_n < 1:
        raise ValueError("Need enough matched samples for train/validation/test split.")
    generator = torch.Generator().manual_seed(seed)
    splits = random_split(dataset, [train_n, val_n, test_n], generator=generator)
    return splits[0], splits[1], splits[2] if test_n else None


def save_checkpoint(model, args, path, val_loss, epoch, target_columns, metadata_features, metadata_mean, metadata_std):
    torch.save(
        {
            "model_name": args.model_name,
            "target_columns": target_columns,
            "epoch": epoch,
            "val_loss": val_loss,
            "state_dict": model.state_dict(),
            "task": "presence_then_abundance_if_present",
            "multi_target": True,
            "abundance_loss": "SmoothL1/Huber on log1p(count), positives only",
            "abundance_loss_weight": args.abundance_loss_weight,
            "nan_fill_value": args.nan_fill_value,
            "local_files_only": args.local_files_only,
            "include_metadata": args.include_metadata,
            "metadata_only": args.metadata_only,
            "metadata_features": metadata_features,
            "metadata_standardization": "train_mean_std" if metadata_features else "none",
            "metadata_mean": metadata_mean.tolist() if metadata_mean is not None else None,
            "metadata_std": metadata_std.tolist() if metadata_std is not None else None,
            "shared_head_hidden_dim": args.shared_head_hidden_dim,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "optimize_thresholds": args.optimize_thresholds,
            "report_threshold_grid": args.report_threshold_grid,
            "abundance_loss_weight_grid": args.abundance_loss_weight_grid,
            "skip_threshold_optimization": args.skip_threshold_optimization,
        },
        path,
    )


def set_seed(seed):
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
    parser.add_argument("--top-n-species", type=int, default=10)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--include-metadata", action="store_true")
    parser.add_argument("--metadata-only", action="store_true", help="Train the two-stage heads from metadata only; skip Granite and tile tensors.")
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--metadata-hidden-dim", type=int, default=64)
    parser.add_argument("--metadata-embedding-dim", type=int, default=64)
    parser.add_argument("--shared-head-hidden-dim", type=int, default=0, help="Optional shared trainable trunk before separate presence/abundance heads. Lambda grids enable this automatically when the backbone is frozen.")
    parser.add_argument("--skip-sst-summary", action="store_true")
    parser.add_argument("--event-id-column", default="REFERENCE")
    parser.add_argument("--year-column", default="YEAR")
    parser.add_argument("--month-column", default="MONTH")
    parser.add_argument("--lat-column", default="LAT_DD")
    parser.add_argument("--lon-column", default="LON_DD")
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--max-km", type=float, default=15.0)
    parser.add_argument("--tile-progress-every", type=int, default=100000)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "model_runs" / "granite_two_stage")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--train-backbone", action="store_true")
    parser.add_argument("--abundance-loss-weight", type=float, default=1.0)
    parser.add_argument("--abundance-loss-weight-grid", type=float, nargs="+", help="Train one fresh two-stage model per lambda_abundance value and write a grid summary.")
    parser.add_argument("--optimize-thresholds", action="store_true", help="Sweep validation F1 thresholds and apply species-specific thresholds to the test set.")
    parser.add_argument("--report-threshold-grid", action="store_true", help="Write and print metrics for every threshold in the threshold grid.")
    parser.add_argument("--skip-threshold-optimization", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


if __name__ == "__main__":
    main()
