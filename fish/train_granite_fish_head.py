#!/usr/bin/env python3
"""Fine-tune a fish abundance head on top of Granite Geospatial Ocean.

Expected input is a manifest made by make_crcp_fish_tile_manifest.py. Each row
points to one Granite-ready .npz tile from satellite/extract_tiles.py and has
three CRCP abundance targets:

  masked_goby, bluehead, bicolor_damselfish

Targets are trained in log1p abundance space. Predictions saved by this script
are also in log1p space unless converted after inference.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from transformers import AutoModel
except ImportError as exc:
    raise SystemExit(
        "transformers is required. Install on HPC with something like:\n"
        "  pip install torch transformers accelerate\n"
    ) from exc


MODEL_NAME = "ibm-granite/granite-geospatial-ocean"
TARGET_COLUMNS = ["masked_goby", "bluehead", "bicolor_damselfish"]


@dataclass
class Batch:
    pixel_values: torch.Tensor
    targets: torch.Tensor


class FishTileDataset(Dataset):
    def __init__(self, manifest_csv: Path) -> None:
        self.rows = []
        with manifest_csv.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No rows found in manifest: {manifest_csv}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        tile_path = Path(row["tile_path"])
        with np.load(tile_path, allow_pickle=False) as z:
            data = z["data"].astype(np.float32)

        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        targets = np.array([float(row[col]) for col in TARGET_COLUMNS], dtype=np.float32)
        targets = np.log1p(targets)
        return torch.from_numpy(data), torch.from_numpy(targets)


class GraniteFishRegressor(nn.Module):
    def __init__(
        self,
        model_name: str,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        feature_dim = infer_feature_dim(self.backbone)
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = call_backbone(self.backbone, pixel_values)
        pooled = pool_backbone_outputs(outputs)
        return self.head(pooled)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = FishTileDataset(args.manifest_csv)
    train_ds, val_ds = split_dataset(dataset, args.val_fraction, args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = GraniteFishRegressor(
        model_name=args.model_name,
        out_dim=len(TARGET_COLUMNS),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_backbone=not args.train_backbone,
    ).to(device)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.SmoothL1Loss()

    best_val = math.inf
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        print(f"epoch {epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f}", flush=True)

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, args, args.out_dir / "best_fish_head.pt", val_loss, epoch)

    save_checkpoint(model, args, args.out_dir / "last_fish_head.pt", best_val, args.epochs)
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
    for pixel_values, targets in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        preds = model(pixel_values)
        loss = loss_fn(preds, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * pixel_values.size(0)
        total_n += pixel_values.size(0)
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    for pixel_values, targets in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(pixel_values)
        loss = loss_fn(preds, targets)
        total_loss += float(loss) * pixel_values.size(0)
        total_n += pixel_values.size(0)
    return total_loss / max(total_n, 1)


def call_backbone(backbone: nn.Module, pixel_values: torch.Tensor):
    try:
        return backbone(pixel_values=pixel_values)
    except TypeError:
        return backbone(pixel_values)


def pool_backbone_outputs(outputs) -> torch.Tensor:
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return outputs.pooler_output
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        x = outputs.last_hidden_state
    elif isinstance(outputs, (tuple, list)):
        x = outputs[0]
    else:
        x = outputs

    if x.ndim == 4:
        return x.mean(dim=(2, 3))
    if x.ndim == 3:
        return x.mean(dim=1)
    if x.ndim == 2:
        return x
    raise RuntimeError(f"Do not know how to pool backbone output with shape {tuple(x.shape)}")


def infer_feature_dim(backbone: nn.Module) -> int:
    config = getattr(backbone, "config", None)
    for name in ("hidden_size", "hidden_dim", "embed_dim", "encoder_embed_dim"):
        value = getattr(config, name, None)
        if isinstance(value, int):
            return value

    with torch.no_grad():
        dummy = torch.zeros(1, 17, 42, 42)
        outputs = call_backbone(backbone, dummy)
        return int(pool_backbone_outputs(outputs).shape[-1])


def split_dataset(dataset: Dataset, val_fraction: float, seed: int) -> tuple[Dataset, Dataset]:
    val_n = max(1, int(len(dataset) * val_fraction))
    train_n = len(dataset) - val_n
    if train_n < 1:
        raise ValueError("Need at least two matched samples for train/validation split.")
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_n, val_n], generator=generator)


def save_checkpoint(
    model: GraniteFishRegressor,
    args: argparse.Namespace,
    path: Path,
    val_loss: float,
    epoch: int,
) -> None:
    torch.save(
        {
            "model_name": args.model_name,
            "target_columns": TARGET_COLUMNS,
            "epoch": epoch,
            "val_loss": val_loss,
            "state_dict": model.state_dict(),
            "head_architecture": "LayerNorm -> Linear -> GELU -> Dropout -> Linear -> GELU -> Dropout -> Linear",
            "target_transform": "log1p",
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
    parser.add_argument("--manifest-csv", type=Path, default=Path(__file__).resolve().parent / "crcp_top3_fish_tile_manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "model_runs" / "granite_top3_head")
    parser.add_argument("--model-name", default=MODEL_NAME)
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
    parser.add_argument("--train-backbone", action="store_true", help="Fine-tune Granite too. Default trains only the fish head.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
