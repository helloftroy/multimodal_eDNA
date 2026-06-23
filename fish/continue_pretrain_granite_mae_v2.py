#!/usr/bin/env python3
"""Proper MAE-style continued pretraining for Granite Sentinel-3 tile encoders.

KEY DIFFERENCE FROM v1: the encoder sees ONLY visible patch tokens.

v1 (broken):  patchify → zero masked patches → unpatchify → full tile to encoder
              The encoder can trivially ignore zeroed regions; no real context learning.

v2 (correct): patchify → select visible tokens → encoder (short sequence, ~110/441)
              decoder receives visible embeddings + learned mask tokens at masked positions
              → reconstructs all patches → loss on masked patches only

The encoder is forced to build genuine contextual representations because the
masked positions are completely absent from its input.

Checkpoints save backbone_merged_state_dict (LoRA folded in) so they are
directly loadable by downstream fish abundance scripts via build_granite_backbone.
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
    from train_granite_fish_head import MODEL_NAME, build_granite_backbone
except ModuleNotFoundError:
    from fish.train_granite_fish_head import MODEL_NAME, build_granite_backbone


PATCH_SIZE = 2
GRID_SIZE = 21
PATCH_COUNT = GRID_SIZE * GRID_SIZE   # 441
CHANNELS = 17
TILE_SIZE = 42
PATCH_DIM = CHANNELS * PATCH_SIZE * PATCH_SIZE   # 68


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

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
        with np.load(self.paths[idx], allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        if data.shape != (CHANNELS, TILE_SIZE, TILE_SIZE):
            raise ValueError(f"Expected {(CHANNELS, TILE_SIZE, TILE_SIZE)}, got {data.shape}: {self.paths[idx]}")
        data = np.nan_to_num(data, nan=self.nan_fill_value, posinf=self.nan_fill_value, neginf=self.nan_fill_value)
        return torch.from_numpy(data)


# ---------------------------------------------------------------------------
# LoRA (unchanged from v1)
# ---------------------------------------------------------------------------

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
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


# ---------------------------------------------------------------------------
# Backbone introspection
# ---------------------------------------------------------------------------

def _getattr_path(obj, path: str):
    """Walk a dotted path like 'encoder.blocks'; return None if any step fails."""
    try:
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return None


def _find_first(obj, *paths: str):
    """Return the first non-None result from trying each dotted path in order.
    Uses explicit `is None` checks so nn.Parameter tensors are safe to handle."""
    for path in paths:
        result = _getattr_path(obj, path)
        if result is not None:
            return result
    return None


def introspect_backbone(backbone: nn.Module) -> dict:
    """
    Find the internal ViT components needed for token-level MAE.
    Tries common attribute paths used by Prithvi / TerraTorch ViTs.
    Raises RuntimeError with a diagnostic message if critical parts are missing.
    """
    # Try inner model first in case TerraTorch wraps the ViT
    candidates = [backbone]
    for attr in ("model", "encoder", "vit", "backbone", "base_model"):
        inner = _getattr_path(backbone, attr)
        if inner is not None and isinstance(inner, nn.Module):
            candidates.append(inner)

    patch_embed = pos_embed = blocks = norm = cls_token = temporal_embed = None
    for obj in candidates:
        if patch_embed is None:
            patch_embed = _find_first(obj, "patch_embed", "patch_embedding")
        if pos_embed is None:
            pos_embed = _find_first(obj, "pos_embed", "position_embeddings")
        if blocks is None:
            blocks = _find_first(obj, "blocks", "layers")
        if norm is None:
            norm = _find_first(obj, "norm", "layernorm")
        if cls_token is None:
            cls_token = _find_first(obj, "cls_token")
        if temporal_embed is None:
            temporal_embed = _find_first(obj, "temporal_embed", "temporal_encoding")

    missing = [k for k, v in [("patch_embed", patch_embed), ("pos_embed", pos_embed), ("blocks", blocks), ("norm", norm)] if v is None]
    if missing:
        top_level = [n for n, _ in backbone.named_children()]
        raise RuntimeError(
            f"Could not locate backbone components for proper MAE: {missing}.\n"
            f"Top-level backbone children: {top_level}\n"
            "Update the attribute paths in introspect_backbone() to match your TerraTorch version."
        )

    return {
        "patch_embed": patch_embed,
        "pos_embed": pos_embed,
        "blocks": blocks,
        "norm": norm,
        "cls_token": cls_token,
        "temporal_embed": temporal_embed,
    }


# ---------------------------------------------------------------------------
# Proper MAE encoder (plain class, not nn.Module, to avoid duplicate registration)
# ---------------------------------------------------------------------------

class ProperMAEEncoder:
    """
    Wraps the Granite backbone to accept only visible patch tokens.
    Not an nn.Module — backbone owns all parameters; this is a thin dispatch shim.
    At downstream inference, call_backbone_encoder is used as normal (full tile).
    """

    def __init__(self, backbone: nn.Module, components: dict):
        self.backbone = backbone
        self._patch_embed  = components["patch_embed"]
        self._pos_embed    = components["pos_embed"]    # nn.Parameter
        self._blocks       = components["blocks"]       # nn.ModuleList
        self._norm         = components["norm"]
        # Only keep cls_token / temporal_embed if they are actual tensors/Parameters,
        # not boolean flags that the backbone may store under the same attribute name.
        raw_cls = components["cls_token"]
        raw_tem = components["temporal_embed"]
        self._cls_token    = raw_cls if isinstance(raw_cls, (torch.Tensor, nn.Parameter)) else None
        self._temporal_emb = raw_tem if isinstance(raw_tem, (torch.Tensor, nn.Parameter)) else None
        self.has_cls = self._cls_token is not None

    def _spatial_pos_embed(self, n_patches: int, device, dtype) -> torch.Tensor:
        """[1, n_patches, D] — strip cls slot if present."""
        pos = self._pos_embed
        if isinstance(pos, nn.Parameter):
            pos = pos.data
        pos = pos.to(device=device, dtype=dtype)
        if self.has_cls and pos.shape[1] == n_patches + 1:
            return pos[:, 1:, :]
        return pos[:, :n_patches, :]

    def embed_all_patches(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] → [B, N, D] with positional encoding added."""
        x5d = x.unsqueeze(2)                       # [B, C, 1, H, W]
        tokens = self._patch_embed(x5d)

        # Normalize to [B, N, D] regardless of patch_embed output shape
        if tokens.ndim == 5:
            tokens = tokens.flatten(2).transpose(1, 2)
        elif tokens.ndim == 4:
            tokens = tokens.flatten(2).transpose(1, 2)
        # strip cls if patch_embed already prepended it
        if tokens.shape[1] == PATCH_COUNT + 1:
            tokens = tokens[:, 1:, :]
        if tokens.shape[1] != PATCH_COUNT:
            raise RuntimeError(
                f"Expected {PATCH_COUNT} tokens from patch_embed, got {tokens.shape[1]}. "
                "Check GRID_SIZE / PATCH_SIZE constants match the backbone config."
            )

        # Add positional embedding
        pos = self._spatial_pos_embed(PATCH_COUNT, tokens.device, tokens.dtype)
        tokens = tokens + pos

        # Temporal embedding (constant with T=1, a bias on all tokens)
        if self._temporal_emb is not None:
            t = self._temporal_emb
            if isinstance(t, nn.Parameter):
                t = t.data
            t = t.to(device=tokens.device, dtype=tokens.dtype)
            t = t.reshape(-1, tokens.shape[-1])[:1]    # [1, D]
            tokens = tokens + t.unsqueeze(1)

        return tokens   # [B, N, D]

    def encode_visible(self, x: torch.Tensor, visible_idx: torch.Tensor) -> torch.Tensor:
        """
        x:           [B, C, H, W]
        visible_idx: [B, N_vis]  indices of unmasked patches

        Returns:     [B, N_vis, D]  — only visible tokens after full encoder pass
        """
        tokens = self.embed_all_patches(x)          # [B, N, D]
        D = tokens.shape[-1]

        # Select visible tokens: each carries its positional encoding
        vis = torch.gather(tokens, 1, visible_idx.unsqueeze(-1).expand(-1, -1, D))

        # Full transformer pass on the short sequence
        for block in self._blocks:
            vis = block(vis)
        vis = self._norm(vis)
        return vis   # [B, N_vis, D]


# ---------------------------------------------------------------------------
# Lightweight MAE decoder (proper transformer)
# ---------------------------------------------------------------------------

class _DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class MAEDecoder(nn.Module):
    """
    Input:  visible encoder tokens + learned mask tokens placed at masked positions
    Output: per-patch reconstruction [B, N, patch_dim]; loss computed externally.

    decoder_dim can differ from encoder_dim — proj maps between them.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, depth: int, heads: int,
                 patch_count: int, patch_dim: int, dropout: float = 0.0):
        super().__init__()
        self.decoder_dim = decoder_dim
        self.proj       = nn.Linear(encoder_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.pos_embed  = nn.Parameter(torch.zeros(1, patch_count, decoder_dim))
        self.blocks     = nn.ModuleList([_DecoderBlock(decoder_dim, heads, dropout=dropout) for _ in range(depth)])
        self.norm       = nn.LayerNorm(decoder_dim)
        self.pred       = nn.Linear(decoder_dim, patch_dim, bias=True)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, visible_tokens: torch.Tensor, visible_idx: torch.Tensor, n_total: int) -> torch.Tensor:
        """
        visible_tokens: [B, N_vis, encoder_dim]
        visible_idx:    [B, N_vis]
        Returns:        [B, n_total, patch_dim]
        """
        B, N_vis, _ = visible_tokens.shape
        D = self.decoder_dim

        vis = self.proj(visible_tokens)                                    # [B, N_vis, D]
        # Cast mask_token/pos_embed to match vis dtype (float32 params → bf16 under AMP)
        full = self.mask_token.to(dtype=vis.dtype).expand(B, n_total, D).clone()
        full.scatter_(1, visible_idx.unsqueeze(-1).expand(-1, -1, D), vis)
        full = full + self.pos_embed[:, :n_total, :].to(dtype=vis.dtype)

        for block in self.blocks:
            full = block(full)
        return self.pred(self.norm(full))   # [B, N, patch_dim]


# ---------------------------------------------------------------------------
# MAE forward + loss
# ---------------------------------------------------------------------------

def sample_mask(batch_size: int, patch_count: int, mask_ratio: float, device: torch.device):
    """
    Returns (mask, visible_idx, masked_idx).
    mask:        [B, N] bool — True means masked
    visible_idx: [B, N_vis]
    masked_idx:  [B, N_mask]
    """
    n_mask = max(1, min(patch_count - 1, int(round(mask_ratio * patch_count))))
    n_vis  = patch_count - n_mask
    ids    = torch.rand(batch_size, patch_count, device=device).argsort(dim=1)
    visible_idx = ids[:, :n_vis]
    masked_idx  = ids[:, n_vis:]
    mask = torch.ones(batch_size, patch_count, dtype=torch.bool, device=device)
    mask.scatter_(1, visible_idx, False)
    return mask, visible_idx, masked_idx


def patchify(batch: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] → [B, N, patch_dim]"""
    B, C, H, W = batch.shape
    x = batch.reshape(B, C, GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return x.reshape(B, PATCH_COUNT, PATCH_DIM)


def mae_loss(
    encoder: ProperMAEEncoder,
    decoder: MAEDecoder,
    batch: torch.Tensor,
    mask_ratio: float,
    loss_name: str,
) -> torch.Tensor:
    B = batch.shape[0]
    patches = patchify(batch)                                              # [B, N, patch_dim]
    mask, visible_idx, _ = sample_mask(B, PATCH_COUNT, mask_ratio, batch.device)
    visible_enc = encoder.encode_visible(batch, visible_idx)               # [B, N_vis, D]
    pred = decoder(visible_enc, visible_idx, PATCH_COUNT)                  # [B, N, patch_dim]
    diff = pred - patches
    per_patch = diff.abs().mean(-1) if loss_name == "l1" else diff.square().mean(-1)
    mask_f = mask.to(per_patch.dtype)
    return (per_patch * mask_f).sum() / mask_f.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_args(args)

    device    = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = resolve_amp_dtype(args.amp_dtype, device)
    print(f"Device: {device}  AMP: {amp_dtype}", flush=True)

    tile_paths = load_or_build_tile_manifest(args)
    train_paths, val_paths = split_paths(tile_paths, args.val_fraction, args.seed, args.max_train_tiles, args.max_val_tiles)
    if not train_paths or not val_paths:
        raise SystemExit("Need at least one training and one validation tile.")
    print(f"Train tiles: {len(train_paths):,}  Val tiles: {len(val_paths):,}", flush=True)

    train_loader = DataLoader(
        TilePathDataset(train_paths, args.nan_fill_value),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0, drop_last=True,
    )
    val_loader = DataLoader(
        TilePathDataset(val_paths, args.nan_fill_value),
        batch_size=args.batch_size, shuffle=False,
        num_workers=max(0, min(args.num_workers, 4)),
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0, drop_last=False,
    )

    backbone, load_summary = build_granite_backbone(args.model_name, args.local_files_only)
    print(load_summary, flush=True)
    backbone.to(device)
    freeze_all(backbone)

    lora_modules: list[str] = []
    if args.tune_mode in ("lora", "lora_last_n"):
        lora_modules = inject_lora(backbone, args.lora_rank, args.lora_alpha, args.lora_dropout, args.lora_targets)
        print(f"LoRA modules: {len(lora_modules):,}", flush=True)

    unfrozen_modules: list[str] = []
    if args.tune_mode in ("last_n", "lora_last_n"):
        unfrozen_modules = unfreeze_last_n_blocks(backbone, args.unfreeze_last_n)
        print(f"Unfrozen last-N modules: {len(unfrozen_modules):,}", flush=True)

    write_module_report(args.out_dir, backbone, lora_modules, unfrozen_modules)

    components = introspect_backbone(backbone)
    encoder    = ProperMAEEncoder(backbone, components)

    # Infer encoder_dim from a dummy forward before building the decoder
    encoder_dim = _infer_encoder_dim(encoder, device, amp_dtype, args.mask_ratio)
    print(f"Encoder dim: {encoder_dim}  Decoder: {args.decoder_depth}×{args.decoder_dim}d{args.decoder_heads}h", flush=True)

    decoder = MAEDecoder(
        encoder_dim=encoder_dim,
        decoder_dim=args.decoder_dim,
        depth=args.decoder_depth,
        heads=args.decoder_heads,
        patch_count=PATCH_COUNT,
        patch_dim=PATCH_DIM,
        dropout=args.decoder_dropout,
    ).to(device)

    trainable = list(trainable_params(backbone)) + list(decoder.parameters())
    if not trainable:
        raise SystemExit("No trainable parameters. Check --tune-mode.")
    n_train  = sum(p.numel() for p in trainable if p.requires_grad)
    n_total  = sum(p.numel() for p in backbone.parameters()) + sum(p.numel() for p in decoder.parameters())
    print(f"Trainable params: {n_train:,} / {n_total:,}", flush=True)

    optimizer   = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = resolve_total_steps(args, len(train_loader))
    scheduler   = build_scheduler(optimizer, args.warmup_steps, total_steps, args.lr_schedule)
    state       = TrainState()
    log_path    = args.out_dir / "training_log.csv"
    init_log(log_path)

    start_time      = time.time()
    last_log_time   = start_time
    recent_losses: list[float] = []
    wall_limit      = args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else None
    next_save_time  = (start_time + args.save_every_minutes * 60.0) if args.save_every_minutes > 0 else None

    print(
        f"Starting proper MAE pretraining  total_steps={total_steps:,} "
        f"mask_ratio={args.mask_ratio:.2f}  tune_mode={args.tune_mode}",
        flush=True,
    )

    while state.step < total_steps:
        backbone.train()
        decoder.train()
        for batch in train_loader:
            if state.step >= total_steps:
                break
            if wall_limit is not None and time.time() - start_time >= wall_limit:
                print("Wall-clock limit reached; saving and exiting.", flush=True)
                _save(args.out_dir, "checkpoint_walltime.pt", backbone, decoder, optimizer, scheduler, state, args)
                return

            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp_dtype):
                loss = mae_loss(encoder, decoder, batch, args.mask_ratio, args.loss)
            loss.backward()
            if args.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip_norm)
            optimizer.step()
            scheduler.step()

            state.step += 1
            recent_losses.append(float(loss.detach().cpu()))
            if len(recent_losses) > args.log_every_steps:
                recent_losses.pop(0)

            now             = time.time()
            should_log      = state.step == 1 or state.step % args.log_every_steps == 0
            should_val      = state.step % args.val_every_steps == 0 or state.step == total_steps
            should_save_s   = args.save_every_steps > 0 and state.step % args.save_every_steps == 0
            should_save_t   = next_save_time is not None and now >= next_save_time

            val_loss = None
            if should_val:
                val_loss = evaluate(encoder, decoder, val_loader, device, amp_dtype, args)
                if state.best_val_loss is None or val_loss < state.best_val_loss:
                    state.best_val_loss = val_loss
                    _save(args.out_dir, "checkpoint_best_val.pt", backbone, decoder, optimizer, scheduler, state, args)
                backbone.train()
                decoder.train()

            if should_log:
                elapsed  = now - start_time
                sps      = (now - last_log_time) / max(1, args.log_every_steps)
                last_log_time = now
                row = {
                    "step": state.step, "epoch": state.epoch,
                    "train_loss": float(np.mean(recent_losses)),
                    "val_loss": val_loss if val_loss is not None else "",
                    "lr": scheduler.get_last_lr()[0],
                    "seconds_per_step_recent": sps,
                    "tiles_per_sec_recent": args.batch_size / max(sps, 1e-9),
                    "elapsed_hours": elapsed / 3600.0,
                    "estimated_steps_48h": 48.0 * 3600.0 / max(sps, 1e-9),
                    "mask_ratio": args.mask_ratio,
                    "trainable_params": n_train,
                }
                append_log(log_path, row)
                print(
                    "step={step:,} loss={train_loss:.6f} val={val} "
                    "lr={lr:.3g} s/step={sps:.3f} h={elapsed:.2f}".format(
                        step=state.step, train_loss=row["train_loss"],
                        val=f"{val_loss:.6f}" if val_loss is not None else "NA",
                        lr=row["lr"], sps=sps, elapsed=row["elapsed_hours"],
                    ),
                    flush=True,
                )

            if should_save_s or should_save_t:
                _save(args.out_dir, f"checkpoint_step{state.step:08d}.pt", backbone, decoder, optimizer, scheduler, state, args)
                _save(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)
                if should_save_t and next_save_time is not None:
                    next_save_time = now + args.save_every_minutes * 60.0

        state.epoch += 1
        _save(args.out_dir, f"checkpoint_epoch{state.epoch:04d}.pt", backbone, decoder, optimizer, scheduler, state, args)
        _save(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)

    _save(args.out_dir, "checkpoint_final.pt", backbone, decoder, optimizer, scheduler, state, args)
    _save(args.out_dir, "checkpoint_latest.pt", backbone, decoder, optimizer, scheduler, state, args)
    print(f"Finished. Outputs: {args.out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    encoder: ProperMAEEncoder,
    decoder: MAEDecoder,
    loader: DataLoader,
    device: torch.device,
    amp_dtype,
    args: argparse.Namespace,
) -> float:
    encoder.backbone.eval()
    decoder.eval()
    losses = []
    for i, batch in enumerate(loader):
        if args.val_batches > 0 and i >= args.val_batches:
            break
        batch = batch.to(device, non_blocking=True)
        with autocast_ctx(device, amp_dtype):
            losses.append(float(mae_loss(encoder, decoder, batch, args.mask_ratio, args.loss).detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _infer_encoder_dim(encoder: ProperMAEEncoder, device, amp_dtype, mask_ratio: float) -> int:
    dummy = torch.zeros(2, CHANNELS, TILE_SIZE, TILE_SIZE, device=device)
    _, vis_idx, _ = sample_mask(2, PATCH_COUNT, mask_ratio, device)
    encoder.backbone.eval()
    with torch.no_grad(), autocast_ctx(device, amp_dtype):
        out = encoder.encode_visible(dummy, vis_idx)
    encoder.backbone.train()
    return int(out.shape[-1])


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def _save(out_dir: Path, name: str, backbone: nn.Module, decoder: MAEDecoder,
          optimizer, scheduler, state: TrainState, args: argparse.Namespace) -> None:
    path = out_dir / name
    tmp  = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "state": asdict(state),
        "args": vars(args),
        "backbone_state_dict": backbone.state_dict(),
        "backbone_merged_state_dict": _merged_backbone_state_dict(backbone),
        "decoder_state_dict": decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }, tmp)
    shutil.move(str(tmp), str(path))
    print(f"Saved: {path}", flush=True)


def _merged_backbone_state_dict(backbone: nn.Module) -> dict[str, torch.Tensor]:
    """Fold LoRA deltas into base Linear weights for downstream compatibility."""
    raw   = backbone.state_dict()
    loras = {name: mod for name, mod in backbone.named_modules() if isinstance(mod, LoRALinear)}
    if not loras:
        return raw
    merged = {k: v for k, v in raw.items() if not any(k.startswith(pfx + ".") for pfx in loras)}
    for pfx, mod in loras.items():
        w = mod.base.weight.detach()
        delta = mod.lora_b.weight.detach() @ mod.lora_a.weight.detach()
        merged[f"{pfx}.weight"] = w + delta * mod.scaling
        if mod.base.bias is not None:
            merged[f"{pfx}.bias"] = mod.base.bias.detach()
    return merged


# ---------------------------------------------------------------------------
# LoRA / unfreeze (unchanged from v1)
# ---------------------------------------------------------------------------

def inject_lora(backbone: nn.Module, rank: int, alpha: float, dropout: float, targets: str) -> list[str]:
    patterns = {
        "attention": ("attn", "attention", "qkv", "query", "key", "value"),
        "mlp":       ("mlp", "fc1", "fc2", "linear1", "linear2"),
        "all":       ("attn", "attention", "qkv", "query", "key", "value", "mlp", "fc1", "fc2", "linear1", "linear2"),
    }[targets]
    inserted: list[str] = []

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(p in full.lower() for p in patterns):
                setattr(parent, name, LoRALinear(child, rank, alpha, dropout))
                inserted.append(full)
            else:
                visit(child, full)

    visit(backbone)
    return inserted


def unfreeze_last_n_blocks(backbone: nn.Module, last_n: int) -> list[str]:
    if last_n <= 0:
        return []
    regexes = [
        re.compile(r"(^|\.)blocks\.(\d+)(\.|$)"),
        re.compile(r"(^|\.)layers\.(\d+)(\.|$)"),
        re.compile(r"(^|\.)encoder\.blocks\.(\d+)(\.|$)"),
    ]
    block_ids: set[int] = set()
    for name, _ in backbone.named_modules():
        for rx in regexes:
            m = rx.search(name)
            if m:
                block_ids.add(int(m.group(2)))
    if not block_ids:
        print("WARNING: could not identify transformer block indices for --unfreeze-last-n.", flush=True)
        return []
    keep = set(sorted(block_ids)[-last_n:])
    unfrozen: list[str] = []
    for name, mod in backbone.named_modules():
        bid = None
        for rx in regexes:
            m = rx.search(name)
            if m:
                bid = int(m.group(2))
                break
        if bid in keep:
            for p in mod.parameters(recurse=False):
                p.requires_grad = True
            unfrozen.append(name)
    return unfrozen


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def freeze_all(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad = False


def trainable_params(m: nn.Module) -> Iterable[nn.Parameter]:
    return (p for p in m.parameters() if p.requires_grad)


def write_module_report(out_dir: Path, backbone: nn.Module, lora: list[str], unfrozen: list[str]) -> None:
    with (out_dir / "module_report.json").open("w") as f:
        json.dump({
            "lora_modules": lora,
            "unfrozen_modules": unfrozen,
            "trainable_parameter_names": [n for n, p in backbone.named_parameters() if p.requires_grad],
            "all_module_names": [n for n, _ in backbone.named_modules() if n],
        }, f, indent=2)


def load_or_build_tile_manifest(args: argparse.Namespace) -> list[str]:
    if args.tile_manifest_csv.exists() and not args.rebuild_manifest:
        paths = _read_manifest(args.tile_manifest_csv)
        if paths:
            print(f"Loaded manifest: {args.tile_manifest_csv} ({len(paths):,})", flush=True)
            return paths
    paths = []
    for d in args.tiles_dir:
        if not d.exists():
            print(f"Skipping missing dir: {d}", flush=True)
            continue
        print(f"Scanning: {d}", flush=True)
        paths.extend(str(p.resolve()) for p in d.rglob("*.npz"))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No .npz tiles found.")
    _write_manifest(args.tile_manifest_csv, paths)
    print(f"Wrote manifest: {args.tile_manifest_csv} ({len(paths):,})", flush=True)
    return paths


def _read_manifest(path: Path) -> list[str]:
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        if "tile_path" not in (reader.fieldnames or []):
            raise SystemExit(f"Manifest missing tile_path column: {path}")
        return [row["tile_path"] for row in reader if row.get("tile_path")]


def _write_manifest(path: Path, paths: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tile_path"])
        w.writeheader()
        for p in paths:
            w.writerow({"tile_path": p})


def split_paths(paths: list[str], val_frac: float, seed: int,
                max_train: int, max_val: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    shuffled = list(paths)
    rng.shuffle(shuffled)
    val_n   = max(1, int(round(len(shuffled) * val_frac)))
    val_p   = shuffled[:val_n]
    train_p = shuffled[val_n:]
    if max_train > 0:
        train_p = train_p[:max_train]
    if max_val > 0:
        val_p = val_p[:max_val]
    return train_p, val_p


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or name == "none":
        return None
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(name)


def autocast_ctx(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def build_scheduler(optimizer, warmup: int, total: int, schedule: str):
    warmup = max(0, min(warmup, total))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(1e-8, (step + 1) / warmup)
        if schedule == "constant":
            return 1.0
        prog = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        return max(0.0, 1.0 - prog) if schedule == "linear" else 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_total_steps(args: argparse.Namespace, loader_len: int) -> int:
    if args.max_steps > 0:
        return args.max_steps
    return max(1, int(math.ceil(args.epochs * loader_len)))


def init_log(path: Path) -> None:
    with path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=[
            "step", "epoch", "train_loss", "val_loss", "lr",
            "seconds_per_step_recent", "tiles_per_sec_recent",
            "elapsed_hours", "estimated_steps_48h", "mask_ratio", "trainable_params",
        ]).writeheader()


def append_log(path: Path, row: dict) -> None:
    with path.open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=list(row)).writerow(row)


def write_args(args: argparse.Namespace) -> None:
    with (args.out_dir / "args.json").open("w") as f:
        json.dump(_jsonable(vars(args)), f, indent=2)


def _jsonable(v):
    if isinstance(v, Path):      return str(v)
    if isinstance(v, dict):      return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_jsonable(x) for x in v]
    return v


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _default_tile_dirs() -> list[Path]:
    base = Path("../satellite/granite_data")
    return [base / n for n in ("tiles", "tiles 2", "tiles 3", "tiles 4") if (base / n).exists()]


# ---------------------------------------------------------------------------
# Arg parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles-dir", action="append", type=Path, default=None)
    p.add_argument("--tile-manifest-csv", type=Path, default=Path("granite_mae_tile_manifest.csv"))
    p.add_argument("--rebuild-manifest", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("model_runs/granite_proper_mae"))
    p.add_argument("--model-name", default=MODEL_NAME)
    p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=20260616)
    # Training
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--epochs", type=float, default=10.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-wall-hours", type=float, default=47.5)
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--max-train-tiles", type=int, default=0)
    p.add_argument("--max-val-tiles", type=int, default=20000)
    # Masking / loss
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--nan-fill-value", type=float, default=0.0)
    p.add_argument("--loss", choices=("mse", "l1"), default="mse")
    p.add_argument("--amp-dtype", choices=("bf16", "fp16", "none"), default="bf16")
    # Optimizer
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--lr-schedule", choices=("cosine", "linear", "constant"), default="cosine")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    # Backbone tuning
    p.add_argument("--tune-mode", choices=("lora", "last_n", "lora_last_n"), default="lora_last_n")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", choices=("attention", "mlp", "all"), default="attention")
    p.add_argument("--unfreeze-last-n", type=int, default=2)
    # Decoder (transformer, not linear head like v1)
    p.add_argument("--decoder-dim",   type=int,   default=256, help="Decoder transformer width.")
    p.add_argument("--decoder-depth", type=int,   default=4,   help="Number of decoder transformer blocks.")
    p.add_argument("--decoder-heads", type=int,   default=8,   help="Decoder attention heads.")
    p.add_argument("--decoder-dropout", type=float, default=0.0)
    # Logging / checkpointing
    p.add_argument("--log-every-steps",   type=int,   default=50)
    p.add_argument("--val-every-steps",   type=int,   default=1000)
    p.add_argument("--val-batches",       type=int,   default=200)
    p.add_argument("--save-every-steps",  type=int,   default=0)
    p.add_argument("--save-every-minutes",type=float, default=0.0)

    args = p.parse_args()
    if not 0.0 < args.mask_ratio < 1.0:
        raise SystemExit("--mask-ratio must be in (0, 1).")
    if not 0.0 < args.val_fraction < 0.5:
        raise SystemExit("--val-fraction must be in (0, 0.5).")
    if args.decoder_dim % args.decoder_heads != 0:
        raise SystemExit(f"--decoder-dim {args.decoder_dim} must be divisible by --decoder-heads {args.decoder_heads}.")
    if args.tiles_dir is None:
        args.tiles_dir = _default_tile_dirs()
    return args


if __name__ == "__main__":
    main()
