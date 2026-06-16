#!/usr/bin/env python3
"""Train a Granite/TerraTorch fish presence-absence classifier.

This script uses the same manifests and raw-CSV matching workflow as
train_granite_fish_head.py, but converts each fish target to binary presence
before training. The model outputs one logit per target taxon/species.
"""

from __future__ import annotations

import argparse
import csv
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
        DEFAULT_METADATA_FEATURES,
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
    from fish.train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        DEFAULT_METADATA_FEATURES,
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


class FishPresenceDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        target_columns: list[str],
        nan_fill_value: float,
        metadata_features: list[str] | None = None,
    ) -> None:
        self.rows = rows
        self.target_columns = target_columns
        self.nan_fill_value = nan_fill_value
        self.metadata_features = metadata_features or []
        self.metadata_mean: np.ndarray | None = None
        self.metadata_std: np.ndarray | None = None
        if not self.rows:
            raise ValueError("No matched rows found for training.")
        missing = [col for col in target_columns if col not in self.rows[0]]
        if missing:
            raise ValueError(f"Target columns missing from training rows: {missing}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        data = np.nan_to_num(data, nan=self.nan_fill_value, posinf=self.nan_fill_value, neginf=self.nan_fill_value)
        targets = np.array([1.0 if float(row[col] or 0.0) > 0.0 else 0.0 for col in self.target_columns], dtype=np.float32)
        if self.metadata_features:
            metadata = metadata_vector(row, self.metadata_features, self.metadata_mean, self.metadata_std)
            return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(targets)
        return torch.from_numpy(data), torch.from_numpy(targets)

    def set_metadata_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.metadata_mean = mean.astype(np.float32)
        self.metadata_std = std.astype(np.float32)


class GraniteFishClassifier(nn.Module):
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
    ) -> None:
        super().__init__()
        self.backbone, load_summary = build_granite_backbone(model_name, local_files_only)
        print(load_summary, flush=True)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.metadata_encoder = None
        head_input_dim = BACKBONE_EMBED_DIM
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

        self.head = nn.Sequential(
            nn.LayerNorm(head_input_dim),
            nn.Linear(head_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, pixel_values: torch.Tensor, metadata: torch.Tensor | None = None) -> torch.Tensor:
        outputs = call_backbone_encoder(self.backbone, pixel_values)
        pooled = pool_encoder_outputs(outputs)
        if self.metadata_encoder is not None:
            if metadata is None:
                raise ValueError("Metadata branch is enabled but no metadata tensor was provided.")
            z_meta = self.metadata_encoder(metadata)
            pooled = torch.cat([pooled, z_meta], dim=1)
        return self.head(pooled)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rows, target_columns = load_training_rows(args)
    if args.prepare_only:
        print("Prepared training rows; exiting before model training because --prepare-only was set.")
        return

    print(
        f"Training one multi-target presence classifier with presence_logits shape [batch, {len(target_columns)}].",
        flush=True,
    )
    metadata_features = resolve_metadata_features(args, rows)
    if metadata_features:
        print(f"Metadata branch enabled with {len(metadata_features)} features: {', '.join(metadata_features)}", flush=True)
    dataset = FishPresenceDataset(rows, target_columns, args.nan_fill_value, metadata_features)
    train_ds, val_ds = split_dataset(dataset, args.val_fraction, args.seed)
    if metadata_features:
        metadata_mean, metadata_std = compute_metadata_normalization(rows, train_ds.indices, metadata_features)
        dataset.set_metadata_normalization(metadata_mean, metadata_std)
        print_metadata_normalization(metadata_features, metadata_mean, metadata_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = GraniteFishClassifier(
        model_name=args.model_name,
        out_dim=len(target_columns),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_backbone=not args.train_backbone,
        local_files_only=args.local_files_only,
        metadata_dim=len(metadata_features),
        metadata_hidden_dim=args.metadata_hidden_dim,
        metadata_embedding_dim=args.metadata_embedding_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = math.inf
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_logits, val_targets = evaluate(model, val_loader, loss_fn, device)
        val_probs = sigmoid_np(val_logits)
        epoch_metrics = classification_metrics(val_targets, val_probs, target_columns, epoch=epoch, split="val")
        metrics_rows.extend(epoch_metrics)
        mean_auc = mean_metric(epoch_metrics, "auroc")
        mean_auprc = mean_metric(epoch_metrics, "auprc")
        mean_f1 = mean_metric(epoch_metrics, "f1")
        mean_acc = mean_metric(epoch_metrics, "accuracy")
        print(
            f"epoch {epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"val_auroc={format_metric(mean_auc)} val_auprc={format_metric(mean_auprc)} "
            f"val_f1={format_metric(mean_f1)} "
            f"val_accuracy={format_metric(mean_acc)}",
            flush=True,
        )
        write_metrics_csv(args.out_dir / "validation_classification_metrics_by_epoch.csv", metrics_rows)
        write_prediction_csv(
            args.out_dir / "validation_classification_predictions_last.csv",
            val_ds,
            rows,
            target_columns,
            val_targets,
            val_logits,
            val_probs,
        )

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, args, args.out_dir / "best_fish_classifier.pt", val_loss, epoch, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
            print_metrics_table(epoch_metrics, title=f"Best validation classification metrics at epoch {epoch:03d}")
            write_prediction_csv(
                args.out_dir / "validation_classification_predictions_best.csv",
                val_ds,
                rows,
                target_columns,
                val_targets,
                val_logits,
                val_probs,
            )

        if epoch == args.epochs:
            print_metrics_table(epoch_metrics, title=f"Final validation classification metrics at epoch {epoch:03d}")

    save_checkpoint(model, args, args.out_dir / "last_fish_classifier.pt", best_val, args.epochs, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
    print(f"Best validation loss: {best_val:.5f}")
    print(f"Checkpoints: {args.out_dir}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0
    for batch in loader:
        pixel_values, metadata, targets = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(pixel_values, metadata)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * pixel_values.size(0)
        total_n += pixel_values.size(0)
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    logit_batches = []
    target_batches = []
    for batch in loader:
        pixel_values, metadata, targets = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        targets = targets.to(device, non_blocking=True)
        logits = model(pixel_values, metadata)
        loss = loss_fn(logits, targets)
        total_loss += float(loss) * pixel_values.size(0)
        total_n += pixel_values.size(0)
        logit_batches.append(logits.detach().cpu().numpy())
        target_batches.append(targets.detach().cpu().numpy())
    logits_np = np.concatenate(logit_batches, axis=0) if logit_batches else np.empty((0, 0), dtype=np.float32)
    targets_np = np.concatenate(target_batches, axis=0) if target_batches else np.empty((0, 0), dtype=np.float32)
    return total_loss / max(total_n, 1), logits_np, targets_np


def unpack_batch(batch):
    if len(batch) == 3:
        pixel_values, metadata, targets = batch
        return pixel_values, metadata, targets
    pixel_values, targets = batch
    return pixel_values, None, targets


def classification_metrics(
    targets: np.ndarray,
    probs: np.ndarray,
    target_columns: list[str],
    epoch: int,
    split: str,
) -> list[dict[str, object]]:
    rows = []
    pred_binary = probs >= 0.5
    for idx, target in enumerate(target_columns):
        y_true = targets[:, idx].astype(np.int32)
        y_prob = probs[:, idx]
        y_pred = pred_binary[:, idx].astype(np.int32)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        rows.append(
            {
                "epoch": epoch,
                "split": split,
                "target": target,
                "n": int(len(y_true)),
                "prevalence": float(y_true.mean()) if len(y_true) else math.nan,
                "auroc": auroc(y_true, y_prob),
                "auprc": auprc(y_true, y_prob),
                "accuracy": safe_div(tp + tn, len(y_true)),
                "precision": precision,
                "recall": recall,
                "f1": safe_div(2 * precision * recall, precision + recall),
                "brier": float(np.mean((y_prob - y_true) ** 2)),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    return rows


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        return math.nan
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    start = 0
    rank = 1.0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (rank + rank + (end - start) - 1) / 2.0
        ranks[order[start:end]] = avg_rank
        rank += end - start
        start = end
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = int(y_true.sum())
    if positives == 0:
        return math.nan
    order = np.argsort(-y_score)
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    precision = tp / np.arange(1, len(sorted_true) + 1)
    return float((precision * sorted_true).sum() / positives)


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def safe_div(numerator: float, denominator: float) -> float:
    return math.nan if denominator == 0 else float(numerator) / float(denominator)


def mean_metric(metrics: list[dict[str, object]], metric: str) -> float:
    values = [float(row[metric]) for row in metrics if math.isfinite(float(row[metric]))]
    return float(np.mean(values)) if values else math.nan


def format_metric(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.4f}"


def print_metrics_table(metrics: list[dict[str, object]], title: str) -> None:
    print(title, flush=True)
    print("target,n,prevalence,auroc,auprc,accuracy,precision,recall,f1,brier,tp,tn,fp,fn", flush=True)
    for row in metrics:
        print(
            f"{row['target']},{row['n']},{format_metric(float(row['prevalence']))},"
            f"{format_metric(float(row['auroc']))},{format_metric(float(row['auprc']))},"
            f"{format_metric(float(row['accuracy']))},"
            f"{format_metric(float(row['precision']))},{format_metric(float(row['recall']))},"
            f"{format_metric(float(row['f1']))},{format_metric(float(row['brier']))},"
            f"{row['tp']},{row['tn']},{row['fp']},{row['fn']}",
            flush=True,
        )


def write_metrics_csv(path: Path, metrics: list[dict[str, object]]) -> None:
    if not metrics:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def write_prediction_csv(
    path: Path,
    val_ds: Dataset,
    source_rows: list[dict[str, str]],
    target_columns: list[str],
    targets: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
) -> None:
    indices = list(getattr(val_ds, "indices", range(len(targets))))
    fieldnames = [
        "row_index",
        "fish_event_id",
        "tile_path",
        "tile_date",
        "fish_time",
        "target",
        "observed_presence",
        "predicted_probability",
        "predicted_presence_0p5",
        "logit",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for out_i, row_index in enumerate(indices):
            source = source_rows[int(row_index)]
            for target_i, target in enumerate(target_columns):
                probability = float(probs[out_i, target_i])
                writer.writerow(
                    {
                        "row_index": int(row_index),
                        "fish_event_id": source.get("fish_event_id", ""),
                        "tile_path": source.get("tile_path", ""),
                        "tile_date": source.get("tile_date", ""),
                        "fish_time": source.get("fish_time", ""),
                        "target": target,
                        "observed_presence": int(targets[out_i, target_i]),
                        "predicted_probability": probability,
                        "predicted_presence_0p5": int(probability >= 0.5),
                        "logit": float(logits[out_i, target_i]),
                    }
                )


def split_dataset(dataset: Dataset, val_fraction: float, seed: int) -> tuple[Dataset, Dataset]:
    val_n = max(1, int(len(dataset) * val_fraction))
    train_n = len(dataset) - val_n
    if train_n < 1:
        raise ValueError("Need at least two matched samples for train/validation split.")
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_n, val_n], generator=generator)


def save_checkpoint(
    model: GraniteFishClassifier,
    args: argparse.Namespace,
    path: Path,
    val_loss: float,
    epoch: int,
    target_columns: list[str],
    metadata_features: list[str],
    metadata_mean: np.ndarray | None,
    metadata_std: np.ndarray | None,
) -> None:
    torch.save(
        {
            "model_name": args.model_name,
            "target_columns": target_columns,
            "epoch": epoch,
            "val_loss": val_loss,
            "state_dict": model.state_dict(),
            "head_architecture": "LayerNorm -> Linear -> GELU -> Dropout -> Linear -> GELU -> Dropout -> Linear",
            "task": "presence_absence",
            "multi_target": True,
            "nan_fill_value": args.nan_fill_value,
            "local_files_only": args.local_files_only,
            "include_metadata": args.include_metadata,
            "metadata_features": metadata_features,
            "metadata_standardization": "train_mean_std" if metadata_features else "none",
            "metadata_mean": metadata_mean.tolist() if metadata_mean is not None else None,
            "metadata_std": metadata_std.tolist() if metadata_std is not None else None,
            "metadata_hidden_dim": args.metadata_hidden_dim,
            "metadata_embedding_dim": args.metadata_embedding_dim,
        },
        path,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--fish-csv", type=Path, help="Raw fish CSV or manifest CSV. Overrides --manifest-csv when provided.")
    parser.add_argument("--dataset-type", choices=["auto", "manifest", "gf_maxn", "fwc_fim", "crcp_long"], default="auto")
    parser.add_argument("--tiles-dir", type=Path, action="append", help="Tile root to search. May be repeated.")
    parser.add_argument("--matched-manifest-csv", type=Path, help="Optional path to save the matched fish/tile table used for training.")
    parser.add_argument("--prepare-only", action="store_true", help="Build/load training rows, optionally write --matched-manifest-csv, then exit before model training.")
    parser.add_argument("--target-columns", nargs="+", help="Target columns for manifests/GF, or scientific names for CRCP/FWC long CSVs.")
    parser.add_argument("--top-n-species", type=int, default=10, help="GF MAXN species targets to choose by event prevalence when --target-columns is omitted.")
    parser.add_argument("--nan-fill-value", type=float, default=0.0, help="Value used for NaN/inf tile pixels before passing tensors to Granite.")
    parser.add_argument("--include-metadata", action="store_true", help="Enable metadata MLP branch and concatenate it with the satellite embedding.")
    parser.add_argument("--metadata-features", nargs="+", help="Metadata feature columns/derived features to use. Defaults to fish/tile lat/lon, match gap/distance, and month sin/cos.")
    parser.add_argument("--metadata-hidden-dim", type=int, default=64)
    parser.add_argument("--metadata-embedding-dim", type=int, default=64)
    parser.add_argument("--skip-sst-summary", action="store_true", help="Skip matched-tile SST finite/NaN summary.")
    parser.add_argument("--event-id-column", default="REFERENCE")
    parser.add_argument("--year-column", default="YEAR")
    parser.add_argument("--month-column", default="MONTH")
    parser.add_argument("--lat-column", default="LAT_DD")
    parser.add_argument("--lon-column", default="LON_DD")
    parser.add_argument("--max-days", type=int, default=3)
    parser.add_argument("--max-km", type=float, default=15.0)
    parser.add_argument("--tile-progress-every", type=int, default=100000)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "model_runs" / "granite_presence_classifier")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", help="Override device, e.g. cuda, cuda:0, cpu, or mps.")
    parser.add_argument("--train-backbone", action="store_true", help="Fine-tune Granite too. Default trains only the classifier head.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
