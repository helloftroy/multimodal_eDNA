#!/usr/bin/env python3
"""MAE-style continued pretraining for Granite Sentinel-3 tile encoders.

This is intentionally self-contained for HPC use. It reuses the same Granite
TerraTorch encoder loading path as the downstream fish models, masks spatial
patches in the input tile, and trains a lightweight reconstruction head plus
optional LoRA adapters and/or the last N encoder blocks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder
except ModuleNotFoundError:
    from fish.train_granite_fish_head import MODEL_NAME, build_granite_backbone, call_backbone_encoder


PATCH_SIZE = 2
GRID_SIZE = 21
PATCH_COUNT = GRID_SIZE * GRID_SIZE
CHANNELS = 17
TILE_SIZE = 42
PATCH_DIM = CHANNELS * PATCH_SIZE * PATCH_SIZE


@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    best_val_loss: float | None = None


class TilePathDataset(Dataset):
    def __init__(self, paths: list[str], nan_fill_value: float):
        self.paths = paths
        self.nan_fill_value = nan_fill_value

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.paths[idx]
        with np.load(path, allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        if data.shape != (CHANNELS, TILE_SIZE, TILE_SIZE):
            raise ValueError(f"Expected tile data shape {(CHANNELS, TILE_SIZE, TILE_SIZE)}, got {data.shape}: {path}")
        data = np.nan_to_num(
            data,
            nan=self.nan_fill_value,
            posinf=self.nan_fill_value,
            neginf=self.nan_fill_value,
        )
        return torch.from_numpy(data)


class ReconstructionHead(nn.Module):
    def __init__(self, embed_dim: int, patch_dim: int, hidden_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, patch_dim),
            )
        else:
            self.net = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, patch_dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.lora_a.to(device=base.weight.device, dtype=base.weight.dtype)
        self.lora_b.to(device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        for param in self.base.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_args(args)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = resolve_amp_dtype(args.amp_dtype, device)
    print(f"Device: {device}", flush=True)
    print(f"AMP dtype: {amp_dtype}", flush=True)

    tile_paths = load_or_build_tile_manifest(args)
    train_paths, val_paths = split_paths(tile_paths, args.val_fraction, args.seed, args.max_train_tiles, args.max_val_tiles)
    if not train_paths or not val_paths:
        raise SystemExit("Need at least one training tile and one validation tile.")
    print(f"Train tiles: {len(train_paths):,}", flush=True)
    print(f"Validation tiles: {len(val_paths):,}", flush=True)

    train_loader = DataLoader(
        TilePathDataset(train_paths, args.nan_fill_value),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        TilePathDataset(val_paths, args.nan_fill_value),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, min(args.num_workers, 4)),
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )

    backbone, load_summary = build_granite_backbone(args.model_name, args.local_files_only)
    print(load_summary, flush=True)
    backbone.to(device)
    freeze_all(backbone)

    lora_modules = []
    if args.tune_mode in ("lora", "lora_last_n"):
        lora_modules = inject_lora(
            backbone,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            targets=args.lora_targets,
        )
        print(f"LoRA modules inserted: {len(lora_modules):,}", flush=True)

    unfrozen_modules = []
    if args.tune_mode in ("last_n", "lora_last_n"):
        unfrozen_modules = unfreeze_last_n_blocks(backbone, args.unfreeze_last_n)
        print(f"Last-N block modules unfrozen: {len(unfrozen_modules):,}", flush=True)

    print_module_report(backbone, lora_modules, unfrozen_modules)
    write_module_report(args.out_dir, backbone, lora_modules, unfrozen_modules)

    embed_dim = infer_token_dim(backbone, train_loader, device, amp_dtype, args.mask_ratio, args.mask_fill_value)
    decoder = ReconstructionHead(embed_dim, PATCH_DIM, args.decoder_hidden_dim, args.decoder_dropout).to(device)

    trainable = list(trainable_parameters(backbone)) + list(decoder.parameters())
    if not trainable:
        raise SystemExit("No trainable parameters found. Check --tune-mode and decoder configuration.")
    trainable_param_count = sum(param.numel() for param in trainable if param.requires_grad)
    total_param_count = sum(param.numel() for param in backbone.parameters()) + sum(param.numel() for param in decoder.parameters())
    print(f"Trainable params: {trainable_param_count:,} / {total_param_count:,}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = resolve_total_steps(args, len(train_loader))
    scheduler = build_scheduler(optimizer, args.warmup_steps, total_steps, args.lr_schedule)
    state = TrainState()
    log_path = args.out_dir / "training_log.csv"
    init_log(log_path)
    wandb_run = init_wandb(args, len(train_paths), len(val_paths), trainable_param_count, total_param_count, total_steps)

    start_time = time.time()
    last_log_time = start_time
    recent_losses = []
    stop_after_seconds = args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else None
    next_save_time = start_time + args.save_every_minutes * 60.0 if args.save_every_minutes > 0 else None

    print(
        "Starting continued pretraining "
        f"(max_steps={total_steps:,}, mask_ratio={args.mask_ratio:.2f}, tune_mode={args.tune_mode})",
        flush=True,
    )

    while state.step < total_steps:
        backbone.train()
        decoder.train()
        for batch in train_loader:
            if state.step >= total_steps:
                break
            if stop_after_seconds is not None and time.time() - start_time >= stop_after_seconds:
                print("Reached wall-clock safety limit; saving and stopping.", flush=True)
                save_checkpoint(args.out_dir, "checkpoint_walltime.pt", backbone, decoder, optimizer, scheduler, state, args)
                finish_wandb(wandb_run, state)
                return

            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_dtype):
                loss = mae_loss(backbone, decoder, batch, args.mask_ratio, args.mask_fill_value, args.loss)
            loss.backward()
            if args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            state.step += 1
            recent_losses.append(float(loss.detach().cpu()))
            if len(recent_losses) > args.log_every_steps:
                recent_losses.pop(0)

            now = time.time()
            should_log = state.step == 1 or state.step % args.log_every_steps == 0
            should_val = state.step % args.val_every_steps == 0 or state.step == total_steps
            should_save_steps = args.save_every_steps > 0 and state.step % args.save_every_steps == 0
            should_save_time = next_save_time is not None and now >= next_save_time

            val_loss = None
            if should_val:
                val_loss = evaluate(backbone, decoder, val_loader, device, amp_dtype, args)
                if state.best_val_loss is None or val_loss < state.best_val_loss:
                    state.best_val_loss = val_loss
                    save_checkpoint(args.out_dir, "checkpoint_best_val.pt", backbone, decoder, optimizer, scheduler, state, args)
                backbone.train()
                decoder.train()

            if should_log:
                elapsed = now - start_time
                recent_sps = (now - last_log_time) / max(1, args.log_every_steps)
                last_log_time = now
                tiles_per_sec = args.batch_size / max(recent_sps, 1e-9)
                row = {
                    "step": state.step,
                    "epoch": state.epoch,
                    "train_loss": float(np.mean(recent_losses)),
                    "val_loss": val_loss if val_loss is not None else "",
                    "lr": scheduler.get_last_lr()[0],
                    "seconds_per_step_recent": recent_sps,
                    "tiles_per_sec_recent": tiles_per_sec,
                    "elapsed_hours": elapsed / 3600.0,
                    "estimated_steps_48h": 48.0 * 3600.0 / max(recent_sps, 1e-9),
                    "mask_ratio": args.mask_ratio,
                    "trainable_params": trainable_param_count,
                }
                append_log(log_path, row)
                log_wandb_step(wandb_run, row)
                print(
                    "step={step:,} train_loss={train_loss:.6f} val_loss={val} "
                    "lr={lr:.3g} sec/step={sps:.3f} elapsed_h={elapsed:.2f}".format(
                        step=state.step,
                        train_loss=row["train_loss"],
                        val=f"{val_loss:.6f}" if val_loss is not None else "NA",
                        lr=row["lr"],
                        sps=recent_sps,
                        elapsed=row["elapsed_hours"],
                    ),
                    flush=True,
                )

            if should_save_steps or should_save_time:
                save_checkpoint(
                    args.out_dir,
                    f"checkpoint_step{state.step:08d}.pt",
                    backbone,
                    decoder,
                    optimizer,
                    scheduler,
                    state,
                    args,
                )
                save_checkpoint(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)
                if should_save_time and next_save_time is not None:
                    next_save_time = now + args.save_every_minutes * 60.0

        state.epoch += 1
        save_checkpoint(
            args.out_dir,
            f"checkpoint_epoch{state.epoch:04d}.pt",
            backbone, decoder, optimizer, scheduler, state, args,
        )
        save_checkpoint(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)

    save_checkpoint(args.out_dir, "checkpoint_final.pt", backbone, decoder, optimizer, scheduler, state, args)
    save_checkpoint(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)
    finish_wandb(wandb_run, state)
    print(f"Finished. Outputs: {args.out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles-dir", action="append", type=Path, default=None, help="Directory containing .npz tiles. Repeatable.")
    parser.add_argument("--tile-manifest-csv", type=Path, default=Path("granite_mae_tile_manifest.csv"))
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("model_runs/granite_mae_pretrain"))
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=20260616)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Overrides --epochs when > 0.")
    parser.add_argument("--max-wall-hours", type=float, default=47.5)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--max-train-tiles", type=int, default=0)
    parser.add_argument("--max-val-tiles", type=int, default=20000)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--mask-fill-value", type=float, default=0.0)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--loss", choices=("mse", "l1"), default="mse")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--lr-schedule", choices=("cosine", "linear", "constant"), default="cosine")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--tune-mode", choices=("lora", "last_n", "lora_last_n"), default="lora")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", choices=("attention", "mlp", "all"), default="attention")
    parser.add_argument("--unfreeze-last-n", type=int, default=2)
    parser.add_argument("--decoder-hidden-dim", type=int, default=0)
    parser.add_argument("--decoder-dropout", type=float, default=0.0)
    parser.add_argument("--log-every-steps", type=int, default=50)
    parser.add_argument("--val-every-steps", type=int, default=1000)
    parser.add_argument("--val-batches", type=int, default=50)
    parser.add_argument("--save-every-steps", type=int, default=2000)
    parser.add_argument("--save-every-minutes", type=float, default=180.0)
    parser.add_argument("--wandb", action="store_true", help="Log MAE pretraining metrics to Weights & Biases. If import/init fails, training continues without W&B.")
    parser.add_argument("--wandb-entity", default="parkmhelen-national-oceanic-and-atmospheric-administration")
    parser.add_argument("--wandb-project", default="granite-mae-pretraining")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default=os.environ.get("WANDB_MODE", "offline"))
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-group", default="")
    parser.add_argument("--wandb-tags", nargs="+")
    args = parser.parse_args()
    if not 0.0 < args.mask_ratio < 1.0:
        raise SystemExit("--mask-ratio must be between 0 and 1.")
    if not 0.0 < args.val_fraction < 0.5:
        raise SystemExit("--val-fraction must be between 0 and 0.5.")
    if args.tiles_dir is None:
        args.tiles_dir = default_tile_dirs()
    return args


def default_tile_dirs() -> list[Path]:
    base = Path("../satellite/granite_data")
    return [base / name for name in ("tiles", "tiles 2", "tiles 3", "tiles 4") if (base / name).exists()]


def load_or_build_tile_manifest(args: argparse.Namespace) -> list[str]:
    if args.tile_manifest_csv.exists() and not args.rebuild_manifest:
        paths = read_manifest(args.tile_manifest_csv)
        if paths:
            print(f"Loaded tile manifest: {args.tile_manifest_csv} ({len(paths):,} paths)", flush=True)
            return paths

    paths = []
    for tile_dir in args.tiles_dir:
        if not tile_dir.exists():
            print(f"Skipping missing tile dir: {tile_dir}", flush=True)
            continue
        print(f"Scanning tile dir: {tile_dir}", flush=True)
        paths.extend(str(path.resolve()) for path in tile_dir.rglob("*.npz"))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No .npz tile files found.")
    write_manifest(args.tile_manifest_csv, paths)
    print(f"Wrote tile manifest: {args.tile_manifest_csv} ({len(paths):,} paths)", flush=True)
    return paths


def read_manifest(path: Path) -> list[str]:
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        if "tile_path" not in (reader.fieldnames or []):
            raise SystemExit(f"Tile manifest must contain tile_path column: {path}")
        return [row["tile_path"] for row in reader if row.get("tile_path")]


def write_manifest(path: Path, paths: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile_path"])
        writer.writeheader()
        for tile_path in paths:
            writer.writerow({"tile_path": tile_path})


def split_paths(
    paths: list[str],
    val_fraction: float,
    seed: int,
    max_train_tiles: int,
    max_val_tiles: int,
) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    shuffled = list(paths)
    rng.shuffle(shuffled)
    val_n = max(1, int(round(len(shuffled) * val_fraction)))
    val_paths = shuffled[:val_n]
    train_paths = shuffled[val_n:]
    if max_train_tiles > 0:
        train_paths = train_paths[:max_train_tiles]
    if max_val_tiles > 0:
        val_paths = val_paths[:max_val_tiles]
    return train_paths, val_paths


def freeze_all(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def trainable_parameters(module: nn.Module) -> Iterable[nn.Parameter]:
    return (param for param in module.parameters() if param.requires_grad)


def inject_lora(backbone: nn.Module, rank: int, alpha: float, dropout: float, targets: str) -> list[str]:
    inserted = []
    target_patterns = {
        "attention": ("attn", "attention", "qkv", "query", "key", "value"),
        "mlp": ("mlp", "fc1", "fc2", "linear1", "linear2"),
        "all": ("attn", "attention", "qkv", "query", "key", "value", "mlp", "fc1", "fc2", "linear1", "linear2"),
    }[targets]

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and any(pattern in full_name.lower() for pattern in target_patterns):
                setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                inserted.append(full_name)
            else:
                visit(child, full_name)

    visit(backbone)
    return inserted


def unfreeze_last_n_blocks(backbone: nn.Module, last_n: int) -> list[str]:
    if last_n <= 0:
        return []
    block_regexes = [
        re.compile(r"(^|\.)blocks\.(\d+)(\.|$)"),
        re.compile(r"(^|\.)layers\.(\d+)(\.|$)"),
        re.compile(r"(^|\.)encoder\.blocks\.(\d+)(\.|$)"),
    ]
    module_names = [name for name, _ in backbone.named_modules() if name]
    block_ids: set[int] = set()
    for name in module_names:
        for regex in block_regexes:
            match = regex.search(name)
            if match:
                block_ids.add(int(match.group(2)))
    if not block_ids:
        print("WARNING: could not identify transformer block names for --unfreeze-last-n.", flush=True)
        return []
    keep_ids = set(sorted(block_ids)[-last_n:])
    unfrozen_modules = []
    for name, module in backbone.named_modules():
        block_id = None
        for regex in block_regexes:
            match = regex.search(name)
            if match:
                block_id = int(match.group(2))
                break
        if block_id in keep_ids:
            for param in module.parameters(recurse=False):
                param.requires_grad = True
            unfrozen_modules.append(name)
    return unfrozen_modules


def write_module_report(out_dir: Path, backbone: nn.Module, lora_modules: list[str], unfrozen_modules: list[str]) -> None:
    report = {
        "lora_modules": lora_modules,
        "unfrozen_modules": unfrozen_modules,
        "trainable_parameter_names": [name for name, param in backbone.named_parameters() if param.requires_grad],
        "all_module_names": [name for name, _ in backbone.named_modules() if name],
    }
    with (out_dir / "module_report.json").open("w") as f:
        json.dump(report, f, indent=2)


def print_module_report(backbone: nn.Module, lora_modules: list[str], unfrozen_modules: list[str]) -> None:
    trainable_names = [name for name, param in backbone.named_parameters() if param.requires_grad]
    print("Granite continued-pretraining module report:", flush=True)
    print(f"  LoRA modules inserted ({len(lora_modules):,}):", flush=True)
    for name in lora_modules:
        print(f"    - {name}", flush=True)
    print(f"  Last-N modules unfrozen ({len(unfrozen_modules):,}):", flush=True)
    for name in unfrozen_modules:
        print(f"    - {name}", flush=True)
    print(f"  Trainable backbone parameters ({len(trainable_names):,}):", flush=True)
    for name in trainable_names:
        print(f"    - {name}", flush=True)


def infer_token_dim(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    mask_ratio: float,
    mask_fill_value: float,
) -> int:
    backbone.eval()
    batch = next(iter(loader)).to(device)
    masked, _, _ = mask_tile_batch(batch, mask_ratio, mask_fill_value)
    with torch.no_grad(), autocast_context(device, amp_dtype):
        outputs = call_backbone_encoder(backbone, masked)
    tokens = patch_tokens_from_outputs(outputs)
    if tokens.shape[1] != PATCH_COUNT:
        raise RuntimeError(f"Expected {PATCH_COUNT} patch tokens, got {tokens.shape[1]}. Raw token shape: {tuple(tokens.shape)}")
    return int(tokens.shape[-1])


def mae_loss(
    backbone: nn.Module,
    decoder: nn.Module,
    batch: torch.Tensor,
    mask_ratio: float,
    mask_fill_value: float,
    loss_name: str,
) -> torch.Tensor:
    masked_batch, mask, target_patches = mask_tile_batch(batch, mask_ratio, mask_fill_value)
    outputs = call_backbone_encoder(backbone, masked_batch)
    tokens = patch_tokens_from_outputs(outputs)
    pred = decoder(tokens)
    per_patch = pred - target_patches
    if loss_name == "l1":
        per_patch_loss = per_patch.abs().mean(dim=-1)
    else:
        per_patch_loss = per_patch.square().mean(dim=-1)
    mask_float = mask.to(per_patch_loss.dtype)
    return (per_patch_loss * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def mask_tile_batch(
    batch: torch.Tensor,
    mask_ratio: float,
    mask_fill_value: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    patches = patchify(batch)
    batch_size, patch_count, _ = patches.shape
    mask_count = max(1, min(patch_count - 1, int(round(mask_ratio * patch_count))))
    noise = torch.rand(batch_size, patch_count, device=batch.device)
    mask_indices = noise.argsort(dim=1)[:, :mask_count]
    mask = torch.zeros(batch_size, patch_count, dtype=torch.bool, device=batch.device)
    mask.scatter_(1, mask_indices, True)
    corrupted = patches.clone()
    corrupted[mask] = mask_fill_value
    return unpatchify(corrupted), mask, patches


def patchify(batch: torch.Tensor) -> torch.Tensor:
    bsz, channels, height, width = batch.shape
    if (channels, height, width) != (CHANNELS, TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Expected batch shape [B,{CHANNELS},{TILE_SIZE},{TILE_SIZE}], got {tuple(batch.shape)}")
    x = batch.reshape(bsz, channels, GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(bsz, PATCH_COUNT, PATCH_DIM)


def unpatchify(patches: torch.Tensor) -> torch.Tensor:
    bsz = patches.shape[0]
    x = patches.reshape(bsz, GRID_SIZE, GRID_SIZE, CHANNELS, PATCH_SIZE, PATCH_SIZE)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(bsz, CHANNELS, TILE_SIZE, TILE_SIZE)


def encoder_output_tensor(outputs) -> torch.Tensor:
    if isinstance(outputs, dict):
        for key in ("last_hidden_state", "features", "x", "out"):
            value = outputs.get(key)
            if isinstance(value, torch.Tensor):
                return value
        for value in outputs.values():
            if isinstance(value, torch.Tensor):
                return value
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)):
        for value in reversed(outputs):
            if isinstance(value, torch.Tensor):
                return value
    if isinstance(outputs, torch.Tensor):
        return outputs
    raise RuntimeError(f"Could not find tensor in backbone output type {type(outputs)!r}")


def patch_tokens_from_outputs(outputs) -> torch.Tensor:
    x = encoder_output_tensor(outputs)
    if x.ndim == 3:
        tokens = x
    elif x.ndim == 4:
        if x.shape[1] >= x.shape[-1]:
            tokens = x.flatten(2).transpose(1, 2)
        else:
            tokens = x.reshape(x.shape[0], -1, x.shape[-1])
    elif x.ndim == 5:
        if x.shape[1] >= x.shape[-1]:
            tokens = x.flatten(2).transpose(1, 2)
        else:
            tokens = x.reshape(x.shape[0], -1, x.shape[-1])
    else:
        raise RuntimeError(f"Unsupported encoder output shape: {tuple(x.shape)}")

    if tokens.shape[1] == PATCH_COUNT + 1:
        return tokens[:, 1:, :]
    if tokens.shape[1] == PATCH_COUNT:
        return tokens
    if tokens.shape[1] > PATCH_COUNT:
        print(
            f"WARNING: encoder returned {tokens.shape[1]} tokens; using the last {PATCH_COUNT} as patch tokens.",
            flush=True,
        )
        return tokens[:, -PATCH_COUNT:, :]
    raise RuntimeError(f"Encoder returned too few tokens for patch reconstruction: {tuple(tokens.shape)}")


@torch.no_grad()
def evaluate(
    backbone: nn.Module,
    decoder: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    args: argparse.Namespace,
) -> float:
    backbone.eval()
    decoder.eval()
    losses = []
    for batch_idx, batch in enumerate(loader):
        if args.val_batches > 0 and batch_idx >= args.val_batches:
            break
        batch = batch.to(device, non_blocking=True)
        with autocast_context(device, amp_dtype):
            loss = mae_loss(backbone, decoder, batch, args.mask_ratio, args.mask_fill_value, args.loss)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or name == "none":
        return None
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return None


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_scheduler(optimizer, warmup_steps: int, total_steps: int, schedule: str):
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / float(warmup_steps))
        if schedule == "constant":
            return 1.0
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        if schedule == "linear":
            return max(0.0, 1.0 - progress)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_total_steps(args: argparse.Namespace, train_loader_len: int) -> int:
    if args.max_steps > 0:
        return args.max_steps
    return max(1, int(math.ceil(args.epochs * train_loader_len)))


def init_log(path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "epoch",
                "train_loss",
                "val_loss",
                "lr",
                "seconds_per_step_recent",
                "tiles_per_sec_recent",
                "elapsed_hours",
                "estimated_steps_48h",
                "mask_ratio",
                "trainable_params",
            ],
        )
        writer.writeheader()


def append_log(path: Path, row: dict) -> None:
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writerow(row)


def init_wandb(
    args: argparse.Namespace,
    train_tiles: int,
    val_tiles: int,
    trainable_param_count: int,
    total_param_count: int,
    total_steps: int,
):
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        print(f"W&B disabled: wandb import failed: {exc}", flush=True)
        return None

    config = {
        **to_jsonable(vars(args)),
        "train_tiles": train_tiles,
        "val_tiles": val_tiles,
        "trainable_params": trainable_param_count,
        "total_params": total_param_count,
        "total_steps": total_steps,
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
            f"W&B enabled: mode={args.wandb_mode} entity={args.wandb_entity} "
            f"project={args.wandb_project} name={run.name if run is not None else '<unknown>'}",
            flush=True,
        )
        return run
    except Exception as exc:
        print(f"W&B disabled: wandb.init failed: {exc}", flush=True)
        return None


def log_wandb_step(wandb_run, row: dict) -> None:
    if wandb_run is None:
        return
    payload = {
        "epoch": row["epoch"],
        "train/loss": row["train_loss"],
        "lr": row["lr"],
        "perf/seconds_per_step_recent": row["seconds_per_step_recent"],
        "perf/tiles_per_sec_recent": row["tiles_per_sec_recent"],
        "time/elapsed_hours": row["elapsed_hours"],
        "time/estimated_steps_48h": row["estimated_steps_48h"],
        "mask_ratio": row["mask_ratio"],
        "trainable_params": row["trainable_params"],
    }
    if row.get("val_loss") != "":
        payload["val/loss"] = row["val_loss"]
    try:
        wandb_run.log(payload, step=int(row["step"]))
    except Exception as exc:
        print(f"W&B warning: run.log failed at step {row['step']}: {exc}", flush=True)


def finish_wandb(wandb_run, state: TrainState) -> None:
    if wandb_run is None:
        return
    try:
        wandb_run.summary["final_step"] = state.step
        wandb_run.summary["final_epoch"] = state.epoch
        if state.best_val_loss is not None:
            wandb_run.summary["best_val_loss"] = state.best_val_loss
        wandb_run.finish()
    except Exception as exc:
        print(f"W&B warning: run.finish failed: {exc}", flush=True)


def save_checkpoint(
    out_dir: Path,
    name: str,
    backbone: nn.Module,
    decoder: nn.Module,
    optimizer,
    scheduler,
    state: TrainState,
    args: argparse.Namespace,
) -> None:
    path = out_dir / name
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "state": asdict(state),
        "args": vars(args),
        "backbone_state_dict": backbone.state_dict(),
        "backbone_merged_state_dict": merged_backbone_state_dict(backbone),
        "decoder_state_dict": decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    torch.save(payload, tmp_path)
    shutil.move(str(tmp_path), str(path))
    print(f"Saved checkpoint: {path}", flush=True)


def merged_backbone_state_dict(backbone: nn.Module) -> dict[str, torch.Tensor]:
    """Return a backbone state dict with LoRA layers folded into Linear weights."""
    raw_state = backbone.state_dict()
    lora_modules = {name: module for name, module in backbone.named_modules() if isinstance(module, LoRALinear)}
    if not lora_modules:
        return raw_state

    merged = {}
    for key, value in raw_state.items():
        if any(key.startswith(prefix + ".") for prefix in lora_modules):
            continue
        merged[key] = value

    for prefix, module in lora_modules.items():
        weight = module.base.weight.detach()
        delta = module.lora_b.weight.detach() @ module.lora_a.weight.detach()
        merged[f"{prefix}.weight"] = weight + delta * module.scaling
        if module.base.bias is not None:
            merged[f"{prefix}.bias"] = module.base.bias.detach()
    return merged


def write_args(args: argparse.Namespace) -> None:
    with (args.out_dir / "args.json").open("w") as f:
        json.dump(to_jsonable(vars(args)), f, indent=2)


def to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
