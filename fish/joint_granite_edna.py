#!/usr/bin/env python3
"""Joint fish-bin and eDNA NMF training on Granite embeddings or tiles.

This script supports three experiment modes:

  frozen_encoder
      Read precomputed granite_emb_0..granite_emb_511 columns from fish/eDNA
      CSVs and train the shared MLP plus task heads jointly.

  lora_joint
      Read tile_path columns, load the TerraTorch Granite encoder, insert LoRA
      adapters into attention Linear layers, optionally unfreeze the last N
      transformer blocks, and train jointly end-to-end.

  two_phase
      Phase 1 trains shared MLP plus all heads jointly from frozen embeddings.
      Phase 2 freezes the shared encoder and eDNA heads, then trains only fish
      presence/hotspot heads.

Fish labels may be supplied as scalar columns named presence_label/hotspot_label,
as multi-species presence_<species>/hotspot_<species> columns, or as ordinary
fish abundance/count target columns from the Granite manifests. In manifest mode,
presence/hotspot labels are derived inside this script, and hotspot thresholds
are computed from train-split positive counts only. Blank combined-manifest fish
targets are masked out.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    from scipy import stats
except ImportError:  # pragma: no cover - HPC images used here normally have scipy.
    stats = None


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    from train_granite_fish_classifier import auprc, auroc, sigmoid_np
    from train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        pool_encoder_outputs,
    )
except ModuleNotFoundError:
    from fish.train_granite_fish_classifier import auprc, auroc, sigmoid_np
    from fish.train_granite_fish_head import (
        BACKBONE_EMBED_DIM,
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        pool_encoder_outputs,
    )


EMBEDDING_DIM = BACKBONE_EMBED_DIM
EPS = 1e-8
MANIFEST_NON_TARGET_COLUMNS = {
    "",
    "tile_path",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "fish_event_id",
    "fish_time",
    "fish_date",
    "fish_year",
    "fish_month",
    "fish_dayofyear",
    "fish_lat",
    "fish_lon",
    "match_day_gap",
    "match_distance_km",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "gear",
    "region",
    "sub_region",
    "source_dataset",
    "dataset_source",
    "LAB",
    "REFERENCE",
}


@dataclass
class PreparedTable:
    df: pd.DataFrame
    numeric_features: list[str]
    categorical_features: list[str]


@dataclass
class FeatureTransform:
    numeric_features: list[str]
    categorical_features: list[str]
    numeric_mean: dict[str, float]
    numeric_std: dict[str, float]
    categories: dict[str, list[str]]
    output_names: list[str]


@dataclass
class Batch:
    fish_embeddings: torch.Tensor | None
    fish_tiles: torch.Tensor | None
    fish_metadata: torch.Tensor
    fish_presence: torch.Tensor
    fish_hotspot: torch.Tensor
    fish_valid: torch.Tensor
    edna_embeddings: torch.Tensor | None
    edna_tiles: torch.Tensor | None
    edna_metadata: torch.Tensor
    edna_16s: torch.Tensor
    edna_18s: torch.Tensor


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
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


class JointGraniteEDNAModel(nn.Module):
    def __init__(
        self,
        metadata_dim: int,
        n_species: int,
        nmf_k_16s: int,
        nmf_k_18s: int,
        shared_dim: int,
        presence_hidden: int,
        hotspot_hidden: int,
        edna_hidden: int,
        dropout: float,
        training_mode: str,
        model_name: str,
        local_files_only: bool,
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
        unfreeze_last_n: int,
    ) -> None:
        super().__init__()
        self.training_mode = training_mode
        self.backbone: nn.Module | None = None
        self.lora_modules: list[str] = []
        self.unfrozen_modules: list[str] = []
        if training_mode == "lora_joint":
            self.backbone, load_summary = build_granite_backbone(model_name, local_files_only)
            print(load_summary, flush=True)
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.lora_modules = inject_lora(self.backbone, lora_rank, lora_alpha, lora_dropout)
            self.unfrozen_modules = unfreeze_last_n_blocks(self.backbone, unfreeze_last_n)
            print(f"LoRA attention modules inserted: {len(self.lora_modules):,}", flush=True)
            print(f"Unfrozen last-block modules: {len(self.unfrozen_modules):,}", flush=True)

        input_dim = EMBEDDING_DIM + metadata_dim
        self.shared_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(shared_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.presence_head = nn.Sequential(
            nn.Linear(shared_dim, presence_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(presence_hidden, n_species),
        )
        self.hotspot_head = nn.Sequential(
            nn.Linear(shared_dim, hotspot_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hotspot_hidden, n_species),
        )
        self.edna_head_16s = nn.Sequential(
            nn.Linear(shared_dim, edna_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(edna_hidden, nmf_k_16s),
        )
        self.edna_head_18s = nn.Sequential(
            nn.Linear(shared_dim, edna_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(edna_hidden, nmf_k_18s),
        )

    def encode_inputs(
        self,
        embeddings: torch.Tensor | None,
        tiles: torch.Tensor | None,
        metadata: torch.Tensor,
    ) -> torch.Tensor:
        if self.training_mode == "lora_joint":
            if self.backbone is None or tiles is None:
                raise ValueError("lora_joint mode requires tile tensors and a Granite backbone.")
            outputs = call_backbone_encoder(self.backbone, tiles)
            granite = pool_encoder_outputs(outputs)
        else:
            if embeddings is None:
                raise ValueError("Frozen/two_phase modes require granite_emb_* columns.")
            granite = embeddings
        return self.shared_encoder(torch.cat([granite, metadata], dim=1))

    def forward_fish(
        self,
        embeddings: torch.Tensor | None,
        tiles: torch.Tensor | None,
        metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode_inputs(embeddings, tiles, metadata)
        return self.presence_head(z), self.hotspot_head(z), z

    def forward_edna(
        self,
        embeddings: torch.Tensor | None,
        tiles: torch.Tensor | None,
        metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode_inputs(embeddings, tiles, metadata)
        return self.edna_head_16s(z), self.edna_head_18s(z), z

    def shared_first_linear(self) -> nn.Linear:
        for module in self.shared_encoder:
            if isinstance(module, nn.Linear):
                return module
        raise RuntimeError("Shared encoder does not contain a Linear layer.")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "args.json", vars(args))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    fish_df = load_fish_tables(args)
    edna_df = load_edna_table(args)
    species = resolve_species(fish_df, args)
    edna_df, nmf16_cols, nmf18_cols = attach_edna_target_arrays(edna_df, args.nmf_k_16s, args.nmf_k_18s)

    fish_prepared = apply_feature_engineering(fish_df)
    edna_prepared = apply_feature_engineering(edna_df)
    train_fish_idx, val_fish_idx = stratified_split_indices(fish_prepared.df, args.val_fraction, args.seed)
    train_edna_idx, val_edna_idx = stratified_split_indices(edna_prepared.df, args.val_fraction, args.seed + 17)
    fish_prepared.df, presence_cols, hotspot_cols, threshold_report = attach_fish_label_arrays(
        fish_prepared.df,
        species,
        train_fish_idx,
        args.hotspot_quantile,
    )

    transform = fit_feature_transform(
        [fish_prepared.df.iloc[train_fish_idx], edna_prepared.df.iloc[train_edna_idx]],
        fish_prepared.numeric_features,
        fish_prepared.categorical_features,
    )
    write_json(args.output_dir / "feature_transform.json", feature_transform_to_json(transform))
    write_lines(args.output_dir / "species.txt", species)
    write_lines(args.output_dir / "metadata_feature_names.txt", transform.output_names)
    pd.DataFrame(threshold_report).to_csv(args.output_dir / "hotspot_thresholds.csv", index=False)

    fish_data = materialize_fish_arrays(fish_prepared.df, transform, presence_cols, hotspot_cols, args)
    edna_data = materialize_edna_arrays(edna_prepared.df, transform, nmf16_cols, nmf18_cols, args)
    print(
        f"Rows: fish train={len(train_fish_idx):,} fish val={len(val_fish_idx):,} "
        f"eDNA train={len(train_edna_idx):,} eDNA val={len(val_edna_idx):,}",
        flush=True,
    )
    print(f"Species targets ({len(species)}): {', '.join(species)}", flush=True)
    print(f"Metadata encoded dim: {len(transform.output_names):,}", flush=True)

    model = JointGraniteEDNAModel(
        metadata_dim=len(transform.output_names),
        n_species=len(species),
        nmf_k_16s=args.nmf_k_16s,
        nmf_k_18s=args.nmf_k_18s,
        shared_dim=args.shared_dim,
        presence_hidden=args.presence_hidden,
        hotspot_hidden=args.hotspot_hidden,
        edna_hidden=args.edna_hidden,
        dropout=args.dropout_rate,
        training_mode=args.training_mode,
        model_name=args.model_name,
        local_files_only=args.local_files_only,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        unfreeze_last_n=args.unfreeze_last_n,
    ).to(device)
    write_module_report(args.output_dir, model)

    if args.training_mode == "two_phase":
        train_two_phase(model, fish_data, edna_data, train_fish_idx, val_fish_idx, train_edna_idx, val_edna_idx, species, device, args)
    else:
        train_epochs(
            model=model,
            fish_data=fish_data,
            edna_data=edna_data,
            train_fish_idx=train_fish_idx,
            val_fish_idx=val_fish_idx,
            train_edna_idx=train_edna_idx,
            val_edna_idx=val_edna_idx,
            species=species,
            device=device,
            args=args,
            epochs=args.epochs,
            phase="joint",
        )

    best_checkpoint = args.output_dir / "best_joint_granite_edna.pt"
    if best_checkpoint.exists():
        checkpoint = torch_load_checkpoint(best_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(
            "Loaded best checkpoint for final diagnostics: "
            f"epoch={checkpoint.get('epoch')} "
            f"val_hotspot_auprc_present_only={format_float(checkpoint.get('best_val_hotspot_auprc_present_only', math.nan))}",
            flush=True,
        )
    final_metrics = evaluate_all(model, fish_data, edna_data, val_fish_idx, val_edna_idx, species, device, args)
    final_metrics["fish_per_species"].to_csv(args.output_dir / "per_species_val_metrics.csv", index=False)
    final_metrics["edna_components"].to_csv(args.output_dir / "edna_val_mse_by_component.csv", index=False)
    save_shared_pc1_correlations(model, fish_data, val_fish_idx, fish_prepared.df, device, args)
    write_comparison_table(args.output_dir, final_metrics["summary"], args.baseline_metrics_csv)
    print(f"Best checkpoint and diagnostics saved in: {args.output_dir}", flush=True)


def train_two_phase(
    model: JointGraniteEDNAModel,
    fish_data: dict[str, Any],
    edna_data: dict[str, Any],
    train_fish_idx: np.ndarray,
    val_fish_idx: np.ndarray,
    train_edna_idx: np.ndarray,
    val_edna_idx: np.ndarray,
    species: list[str],
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    print(f"Two-phase mode: phase1 joint epochs={args.phase1_epochs}, phase2 fish-head epochs={args.phase2_epochs}", flush=True)
    set_two_phase_trainable(model, phase=1)
    train_epochs(model, fish_data, edna_data, train_fish_idx, val_fish_idx, train_edna_idx, val_edna_idx, species, device, args, args.phase1_epochs, "phase1")
    set_two_phase_trainable(model, phase=2)
    train_epochs(model, fish_data, edna_data, train_fish_idx, val_fish_idx, train_edna_idx, val_edna_idx, species, device, args, args.phase2_epochs, "phase2")


def train_epochs(
    model: JointGraniteEDNAModel,
    fish_data: dict[str, Any],
    edna_data: dict[str, Any],
    train_fish_idx: np.ndarray,
    val_fish_idx: np.ndarray,
    train_edna_idx: np.ndarray,
    val_edna_idx: np.ndarray,
    species: list[str],
    device: torch.device,
    args: argparse.Namespace,
    epochs: int,
    phase: str,
) -> None:
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    log_path = args.output_dir / "epoch_metrics.csv"
    best_path = args.output_dir / "best_joint_granite_edna.pt"
    best_score = read_existing_best(log_path) if log_path.exists() else -math.inf
    steps_per_epoch = max(1, math.ceil((len(train_fish_idx) + len(train_edna_idx)) / args.batch_size))

    for epoch in range(1, epochs + 1):
        global_epoch = next_epoch_number(log_path)
        model.train()
        running = defaultdict(float)
        last_epoch_grad = phase in {"joint", "phase1", "phase2"} and epoch == epochs
        grad_diag = {"fish": [], "edna": []}
        hotspot_eligible_counts = []
        for step in range(1, steps_per_epoch + 1):
            batch = make_mixed_batch(fish_data, edna_data, train_fish_idx, train_edna_idx, args, device)
            optimizer.zero_grad(set_to_none=True)
            losses = compute_losses(model, batch, args)
            if last_epoch_grad:
                fish_norm, edna_norm = shared_gradient_norms(model, losses["fish_loss"], losses["weighted_edna_loss"])
                grad_diag["fish"].append(fish_norm)
                grad_diag["edna"].append(edna_norm)
                optimizer.zero_grad(set_to_none=True)
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), args.grad_clip)
            optimizer.step()

            for key, value in losses.items():
                running[key] += float(value.detach().cpu())
            hotspot_eligible_counts.append(float(losses["hotspot_eligible"].detach().cpu()))
            if step % args.log_every_steps == 0:
                denom = float(step)
                print(
                    f"{phase} epoch={global_epoch} step={step}/{steps_per_epoch} "
                    f"fish_loss={running['fish_loss'] / denom:.5f} "
                    f"edna_loss={running['edna_loss'] / denom:.5f} "
                    f"presence_loss={running['presence_loss'] / denom:.5f} "
                    f"hotspot_loss={running['hotspot_loss'] / denom:.5f} "
                    f"hotspot_eligible_mean={np.mean(hotspot_eligible_counts):.2f}",
                    flush=True,
                )

        metrics = evaluate_all(model, fish_data, edna_data, val_fish_idx, val_edna_idx, species, device, args)
        summary = metrics["summary"]
        summary.update(
            {
                "epoch": global_epoch,
                "phase": phase,
                "train_fish_loss": running["fish_loss"] / steps_per_epoch,
                "train_edna_loss": running["edna_loss"] / steps_per_epoch,
                "train_presence_loss": running["presence_loss"] / steps_per_epoch,
                "train_hotspot_loss": running["hotspot_loss"] / steps_per_epoch,
                "mean_hotspot_eligible_rows_per_batch": float(np.mean(hotspot_eligible_counts)) if hotspot_eligible_counts else math.nan,
                "grad_norm_fish_shared_first_linear": mean_or_nan(grad_diag["fish"]),
                "grad_norm_edna_shared_first_linear": mean_or_nan(grad_diag["edna"]),
            }
        )
        append_epoch_metrics(log_path, summary)
        metrics["fish_per_species"].to_csv(args.output_dir / f"per_species_val_metrics_epoch{global_epoch}.csv", index=False)
        metrics["edna_components"].to_csv(args.output_dir / f"edna_val_mse_by_component_epoch{global_epoch}.csv", index=False)
        score = summary["val_hotspot_auprc_present_only_macro"]
        print(
            f"{phase} epoch={global_epoch} "
            f"val_presence_auroc={format_float(summary['val_presence_auroc_macro'])} "
            f"val_presence_auprc={format_float(summary['val_presence_auprc_macro'])} "
            f"val_hotspot_auprc_present_only={format_float(score)} "
            f"edna16_mse={format_float(summary['val_edna_16s_mse_mean'])} "
            f"edna18_mse={format_float(summary['val_edna_18s_mse_mean'])}",
            flush=True,
        )
        if not math.isnan(score) and score >= best_score:
            best_score = score
            save_checkpoint(best_path, model, args, species, score, global_epoch)


def compute_losses(model: JointGraniteEDNAModel, batch: Batch, args: argparse.Namespace) -> dict[str, torch.Tensor]:
    presence_logits, hotspot_logits, _ = model.forward_fish(batch.fish_embeddings, batch.fish_tiles, batch.fish_metadata)
    pred16, pred18, _ = model.forward_edna(batch.edna_embeddings, batch.edna_tiles, batch.edna_metadata)

    presence_raw = nn.functional.binary_cross_entropy_with_logits(presence_logits, batch.fish_presence, reduction="none")
    presence_loss = masked_mean(presence_raw, batch.fish_valid)
    present_mask = (batch.fish_presence > 0.5) & batch.fish_valid
    if present_mask.any():
        hotspot_loss = nn.functional.binary_cross_entropy_with_logits(hotspot_logits[present_mask], batch.fish_hotspot[present_mask])
    else:
        hotspot_loss = hotspot_logits.sum() * 0.0
    loss16 = nn.functional.mse_loss(pred16, batch.edna_16s)
    loss18 = nn.functional.mse_loss(pred18, batch.edna_18s)
    fish_loss = args.lambda_presence * presence_loss + args.lambda_hotspot * hotspot_loss
    edna_loss = args.lambda_edna_16s * loss16 + args.lambda_edna_18s * loss18
    weighted_edna_loss = args.lambda_edna * edna_loss
    return {
        "presence_loss": presence_loss,
        "hotspot_loss": hotspot_loss,
        "edna_16s_loss": loss16,
        "edna_18s_loss": loss18,
        "fish_loss": fish_loss,
        "edna_loss": edna_loss,
        "weighted_edna_loss": weighted_edna_loss,
        "total_loss": fish_loss + weighted_edna_loss,
        "hotspot_eligible": present_mask.float().sum(),
    }


def evaluate_all(
    model: JointGraniteEDNAModel,
    fish_data: dict[str, Any],
    edna_data: dict[str, Any],
    val_fish_idx: np.ndarray,
    val_edna_idx: np.ndarray,
    species: list[str],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    fish_eval = evaluate_fish(model, fish_data, val_fish_idx, species, device, args)
    edna_eval = evaluate_edna(model, edna_data, val_edna_idx, device, args)
    summary = {
        "val_presence_auroc_macro": nanmean(fish_eval["per_species"]["presence_auroc"].to_numpy(float)),
        "val_presence_auprc_macro": nanmean(fish_eval["per_species"]["presence_auprc"].to_numpy(float)),
        "val_hotspot_auprc_present_only_macro": nanmean(fish_eval["per_species"]["hotspot_auprc_present_only"].to_numpy(float)),
        "val_edna_16s_mse_mean": nanmean(edna_eval["components"].query("assay == '16s'")["mse"].to_numpy(float)),
        "val_edna_18s_mse_mean": nanmean(edna_eval["components"].query("assay == '18s'")["mse"].to_numpy(float)),
    }
    return {"summary": summary, "fish_per_species": fish_eval["per_species"], "edna_components": edna_eval["components"]}


def evaluate_fish(
    model: JointGraniteEDNAModel,
    fish_data: dict[str, Any],
    indices: np.ndarray,
    species: list[str],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, pd.DataFrame]:
    model.eval()
    presence_probs = []
    hotspot_probs = []
    y_presence = []
    y_hotspot = []
    y_valid = []
    with torch.no_grad():
        for start in range(0, len(indices), args.eval_batch_size):
            idx = indices[start : start + args.eval_batch_size]
            embeddings, tiles, metadata = fish_inputs_for_indices(fish_data, idx, args, device)
            presence_logits, hotspot_logits, _ = model.forward_fish(embeddings, tiles, metadata)
            presence_probs.append(sigmoid_np(presence_logits.detach().cpu().numpy()))
            hotspot_probs.append(sigmoid_np(hotspot_logits.detach().cpu().numpy()))
            y_presence.append(fish_data["presence"][idx])
            y_hotspot.append(fish_data["hotspot"][idx])
            y_valid.append(fish_data["valid"][idx])
    presence_prob = np.concatenate(presence_probs, axis=0)
    hotspot_given = np.concatenate(hotspot_probs, axis=0)
    presence = np.concatenate(y_presence, axis=0).astype(np.int32)
    hotspot = np.concatenate(y_hotspot, axis=0).astype(np.int32)
    valid = np.concatenate(y_valid, axis=0).astype(bool)

    rows = []
    for j, name in enumerate(species):
        mask = valid[:, j]
        present_mask = mask & (presence[:, j] == 1)
        rows.append(
            {
                "species": name,
                "n": int(mask.sum()),
                "present_n": int((presence[mask, j] == 1).sum()) if mask.any() else 0,
                "hotspot_n": int((hotspot[mask, j] == 1).sum()) if mask.any() else 0,
                "presence_auroc": auroc(presence[mask, j], presence_prob[mask, j]) if mask.any() else math.nan,
                "presence_auprc": auprc(presence[mask, j], presence_prob[mask, j]) if mask.any() else math.nan,
                "hotspot_auprc_present_only": auprc(hotspot[present_mask, j], hotspot_given[present_mask, j]) if present_mask.any() else math.nan,
            }
        )
    return {"per_species": pd.DataFrame(rows)}


def evaluate_edna(
    model: JointGraniteEDNAModel,
    edna_data: dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, pd.DataFrame]:
    model.eval()
    pred16_batches = []
    pred18_batches = []
    with torch.no_grad():
        for start in range(0, len(indices), args.eval_batch_size):
            idx = indices[start : start + args.eval_batch_size]
            embeddings, tiles, metadata = edna_inputs_for_indices(edna_data, idx, args, device)
            pred16, pred18, _ = model.forward_edna(embeddings, tiles, metadata)
            pred16_batches.append(pred16.detach().cpu().numpy())
            pred18_batches.append(pred18.detach().cpu().numpy())
    pred16 = np.concatenate(pred16_batches, axis=0) if pred16_batches else np.empty((0, args.nmf_k_16s))
    pred18 = np.concatenate(pred18_batches, axis=0) if pred18_batches else np.empty((0, args.nmf_k_18s))
    true16 = edna_data["nmf16"][indices]
    true18 = edna_data["nmf18"][indices]
    rows = []
    for j in range(args.nmf_k_16s):
        rows.append({"assay": "16s", "component": j, "mse": float(np.mean((pred16[:, j] - true16[:, j]) ** 2)) if len(pred16) else math.nan})
    for j in range(args.nmf_k_18s):
        rows.append({"assay": "18s", "component": j, "mse": float(np.mean((pred18[:, j] - true18[:, j]) ** 2)) if len(pred18) else math.nan})
    return {"components": pd.DataFrame(rows)}


def make_mixed_batch(
    fish_data: dict[str, Any],
    edna_data: dict[str, Any],
    train_fish_idx: np.ndarray,
    train_edna_idx: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> Batch:
    edna_n = max(1, int(round(args.batch_size * args.edna_batch_fraction)))
    fish_n = max(1, args.batch_size - edna_n)
    fish_idx = sample_fish_indices_by_dataset(fish_data, train_fish_idx, fish_n)
    edna_idx = np.random.choice(train_edna_idx, size=edna_n, replace=len(train_edna_idx) < edna_n)
    fish_embeddings, fish_tiles, fish_metadata = fish_inputs_for_indices(fish_data, fish_idx, args, device)
    edna_embeddings, edna_tiles, edna_metadata = edna_inputs_for_indices(edna_data, edna_idx, args, device)
    return Batch(
        fish_embeddings=fish_embeddings,
        fish_tiles=fish_tiles,
        fish_metadata=fish_metadata,
        fish_presence=torch.as_tensor(fish_data["presence"][fish_idx], dtype=torch.float32, device=device),
        fish_hotspot=torch.as_tensor(fish_data["hotspot"][fish_idx], dtype=torch.float32, device=device),
        fish_valid=torch.as_tensor(fish_data["valid"][fish_idx], dtype=torch.bool, device=device),
        edna_embeddings=edna_embeddings,
        edna_tiles=edna_tiles,
        edna_metadata=edna_metadata,
        edna_16s=torch.as_tensor(edna_data["nmf16"][edna_idx], dtype=torch.float32, device=device),
        edna_18s=torch.as_tensor(edna_data["nmf18"][edna_idx], dtype=torch.float32, device=device),
    )


def sample_fish_indices_by_dataset(fish_data: dict[str, Any], train_idx: np.ndarray, size: int) -> np.ndarray:
    sources = fish_data["dataset_source"][train_idx]
    unique, counts = np.unique(sources, return_counts=True)
    probs = counts / counts.sum()
    chosen_sources = np.random.choice(unique, size=size, replace=True, p=probs)
    out = []
    for source in chosen_sources:
        pool = train_idx[sources == source]
        out.append(np.random.choice(pool))
    return np.asarray(out, dtype=int)


def fish_inputs_for_indices(
    fish_data: dict[str, Any],
    idx: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    metadata = torch.as_tensor(fish_data["metadata"][idx], dtype=torch.float32, device=device)
    if args.training_mode == "lora_joint":
        tiles = load_tile_batch(fish_data["tile_path"][idx], args.nan_fill_value, device)
        return None, tiles, metadata
    embeddings = torch.as_tensor(fish_data["embeddings"][idx], dtype=torch.float32, device=device)
    return embeddings, None, metadata


def edna_inputs_for_indices(
    edna_data: dict[str, Any],
    idx: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    metadata = torch.as_tensor(edna_data["metadata"][idx], dtype=torch.float32, device=device)
    if args.training_mode == "lora_joint":
        tiles = load_tile_batch(edna_data["tile_path"][idx], args.nan_fill_value, device)
        return None, tiles, metadata
    embeddings = torch.as_tensor(edna_data["embeddings"][idx], dtype=torch.float32, device=device)
    return embeddings, None, metadata


def load_tile_batch(paths: np.ndarray, nan_fill_value: float, device: torch.device) -> torch.Tensor:
    tensors = []
    for path in paths:
        with np.load(Path(path), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        data = np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value)
        tensors.append(data)
    return torch.as_tensor(np.stack(tensors, axis=0), dtype=torch.float32, device=device)


def apply_feature_engineering(df: pd.DataFrame) -> PreparedTable:
    """Apply identical spatiotemporal feature engineering to fish and eDNA rows."""
    out = df.copy()
    lat_col = first_existing_column(out, ["lat", "fish_lat", "edna_lat", "tile_lat", "latitude", "decimalLatitude", "LAT_DD"])
    lon_col = first_existing_column(out, ["lon", "fish_lon", "edna_lon", "tile_lon", "longitude", "decimalLongitude", "LON_DD"])
    depth_col = first_existing_column(out, ["depth", "ocean_depth_m", "depth_m", "sample_depth_m", "minimumDepthInMeters"])
    day_col = first_existing_column(out, ["dayofyear", "fish_dayofyear", "tile_dayofyear", "day_of_year", "doy"])
    day_sin_col = first_existing_column(out, ["dayofyear_sin", "fish_dayofyear_sin", "tile_dayofyear_sin"])
    day_cos_col = first_existing_column(out, ["dayofyear_cos", "fish_dayofyear_cos", "tile_dayofyear_cos"])
    date_col = first_existing_column(out, ["fish_time", "edna_time", "eventDateZulu", "eventDate", "tile_date", "date"])
    gear_col = first_existing_column(out, ["gear", "GEAR"])
    source_col = first_existing_column(out, ["dataset_source", "source_dataset"])
    if lat_col is None or lon_col is None or (day_col is None and date_col is None and (day_sin_col is None or day_cos_col is None)):
        available = ", ".join(str(col) for col in out.columns[:80])
        raise SystemExit(
            "Input tables must contain lat/lon and day information. "
            "Accepted lat/lon aliases include lat/fish_lat/edna_lat/tile_lat and lon/fish_lon/edna_lon/tile_lon. "
            "Accepted day aliases include dayofyear/fish_dayofyear/tile_dayofyear, dayofyear sin/cos, "
            "or date columns like fish_time/eventDateZulu/tile_date. "
            f"First available columns: {available}"
        )
    out["_lat"] = pd.to_numeric(out[lat_col], errors="coerce")
    out["_lon"] = pd.to_numeric(out[lon_col], errors="coerce")
    if day_col:
        out["_dayofyear"] = pd.to_numeric(out[day_col], errors="coerce")
    elif date_col:
        out["_dayofyear"] = date_to_dayofyear(out[date_col])
    else:
        out["_dayofyear"] = np.nan
    out["_depth"] = pd.to_numeric(out[depth_col], errors="coerce") if depth_col else 0.0
    out["_gear"] = out[gear_col].fillna("unknown").astype(str) if gear_col else "unknown"
    out["_dataset_source"] = out[source_col].fillna("unknown").astype(str) if source_col else "unknown"
    for freq in (1, 2, 4):
        out[f"lat_sin_f{freq}"] = np.sin(np.deg2rad(out["_lat"] * freq))
        out[f"lat_cos_f{freq}"] = np.cos(np.deg2rad(out["_lat"] * freq))
        out[f"lon_sin_f{freq}"] = np.sin(np.deg2rad(out["_lon"] * freq))
        out[f"lon_cos_f{freq}"] = np.cos(np.deg2rad(out["_lon"] * freq))
    if day_col or date_col:
        out["dayofyear_sin"] = np.sin(2.0 * np.pi * out["_dayofyear"] / 365.25)
        out["dayofyear_cos"] = np.cos(2.0 * np.pi * out["_dayofyear"] / 365.25)
    else:
        out["dayofyear_sin"] = pd.to_numeric(out[day_sin_col], errors="coerce")
        out["dayofyear_cos"] = pd.to_numeric(out[day_cos_col], errors="coerce")
    numeric = [
        "_depth",
        "lat_sin_f1",
        "lat_cos_f1",
        "lat_sin_f2",
        "lat_cos_f2",
        "lat_sin_f4",
        "lat_cos_f4",
        "lon_sin_f1",
        "lon_cos_f1",
        "lon_sin_f2",
        "lon_cos_f2",
        "lon_sin_f4",
        "lon_cos_f4",
        "dayofyear_sin",
        "dayofyear_cos",
    ]
    categorical = ["_gear", "_dataset_source"]
    return PreparedTable(df=out, numeric_features=numeric, categorical_features=categorical)


def fit_feature_transform(frames: list[pd.DataFrame], numeric: list[str], categorical: list[str]) -> FeatureTransform:
    all_train = pd.concat(frames, axis=0, ignore_index=True)
    means = {}
    stds = {}
    output_names = []
    for col in numeric:
        values = pd.to_numeric(all_train[col], errors="coerce").to_numpy(dtype=np.float64)
        mean = float(np.nanmean(values)) if np.isfinite(values).any() else 0.0
        std = float(np.nanstd(values)) if np.isfinite(values).any() else 1.0
        means[col] = mean
        stds[col] = std if std > 0 else 1.0
        output_names.append(col)
    categories = {}
    for col in categorical:
        cats = sorted(str(x) for x in all_train[col].fillna("unknown").astype(str).unique())
        if "unknown" not in cats:
            cats.append("unknown")
        categories[col] = cats
        output_names.extend([f"{col}={cat}" for cat in cats])
    return FeatureTransform(numeric, categorical, means, stds, categories, output_names)


def transform_features(df: pd.DataFrame, transform: FeatureTransform) -> np.ndarray:
    columns = []
    for col in transform.numeric_features:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
        values = np.nan_to_num(values, nan=transform.numeric_mean[col]).astype(np.float32)
        columns.append(((values - transform.numeric_mean[col]) / transform.numeric_std[col]).reshape(-1, 1))
    for col in transform.categorical_features:
        values = df[col].fillna("unknown").astype(str).to_numpy()
        cats = transform.categories[col]
        mat = np.zeros((len(df), len(cats)), dtype=np.float32)
        lookup = {cat: i for i, cat in enumerate(cats)}
        unknown_idx = lookup.get("unknown", len(cats) - 1)
        for row_i, value in enumerate(values):
            mat[row_i, lookup.get(value, unknown_idx)] = 1.0
        columns.append(mat)
    return np.concatenate(columns, axis=1).astype(np.float32) if columns else np.empty((len(df), 0), dtype=np.float32)


def load_fish_tables(args: argparse.Namespace) -> pd.DataFrame:
    frames = []
    for path in args.fish_csv:
        if not path.exists():
            raise SystemExit(f"Missing fish CSV: {path}")
        df = pd.read_csv(path, low_memory=False)
        df = resolve_relative_tile_paths(df, path)
        if "dataset_source" not in df.columns and "source_dataset" not in df.columns:
            df["dataset_source"] = path.stem
        frames.append(df)
    if not frames:
        raise SystemExit("At least one --fish-csv is required.")
    return pd.concat(frames, axis=0, ignore_index=True)


def load_edna_table(args: argparse.Namespace) -> pd.DataFrame:
    if args.edna_csv is not None:
        if not args.edna_csv.exists():
            raise SystemExit(f"Missing eDNA CSV: {args.edna_csv}")
        df = pd.read_csv(args.edna_csv, low_memory=False)
        df = resolve_relative_tile_paths(df, args.edna_csv)
        if "dataset_source" not in df.columns and "source_dataset" not in df.columns:
            df["dataset_source"] = "edna"
        return df
    if args.edna_16s_csv is None or args.edna_18s_csv is None:
        raise SystemExit("Pass either --edna-csv or both --edna-16s-csv and --edna-18s-csv.")
    return merge_edna_assay_tables(
        args.edna_16s_csv,
        args.edna_18s_csv,
        args.nmf_k_16s,
        args.nmf_k_18s,
        args.edna_16s_nmf_csv,
        args.edna_18s_nmf_csv,
    )


def merge_edna_assay_tables(
    path16: Path,
    path18: Path,
    k16: int,
    k18: int,
    nmf_path16: Path | None,
    nmf_path18: Path | None,
) -> pd.DataFrame:
    if not path16.exists():
        raise SystemExit(f"Missing 16S eDNA CSV/manifest: {path16}")
    if not path18.exists():
        raise SystemExit(f"Missing 18S eDNA CSV/manifest: {path18}")
    df16 = pd.read_csv(path16, low_memory=False)
    df18 = pd.read_csv(path18, low_memory=False)
    df16 = resolve_relative_tile_paths(df16, path16)
    df18 = resolve_relative_tile_paths(df18, path18)
    key = first_existing_column(df16, ["group_id", "sample_id", "fish_event_id"]) or first_existing_column(df18, ["group_id", "sample_id", "fish_event_id"])
    if key is None or key not in df16.columns or key not in df18.columns:
        raise SystemExit("Separate eDNA assay manifests must share group_id, sample_id, or fish_event_id.")
    df16 = merge_nmf_score_table_if_needed(df16, "16s", k16, nmf_path16)
    df18 = merge_nmf_score_table_if_needed(df18, "18s", k18, nmf_path18)
    cols16 = resolve_nmf_columns(df16, "16s", k16)
    cols18 = resolve_nmf_columns(df18, "18s", k18)
    left = df16.copy()
    right_keep = [key] + [col for col in df18.columns if col not in left.columns or col in cols18]
    right = df18[right_keep].copy()
    for i, col in enumerate(cols16):
        left[f"nmf_16s_{i}"] = pd.to_numeric(left[col], errors="coerce")
    for i, col in enumerate(cols18):
        right[f"nmf_18s_{i}"] = pd.to_numeric(right[col], errors="coerce")
    keep18 = [key] + [f"nmf_18s_{i}" for i in range(k18)]
    merged = left.merge(right[keep18], on=key, how="inner")
    if merged.empty:
        raise SystemExit(f"No rows after merging eDNA assay manifests on {key}: {path16} / {path18}")
    if "dataset_source" not in merged.columns and "source_dataset" not in merged.columns:
        merged["dataset_source"] = "edna"
    print(f"Merged eDNA assay manifests on {key}: rows={len(merged):,}", flush=True)
    return merged


def merge_nmf_score_table_if_needed(df: pd.DataFrame, assay: str, k: int, score_path: Path | None) -> pd.DataFrame:
    if find_nmf_columns(df, assay, k) is not None:
        return df
    if score_path is None:
        return df
    if not score_path.exists():
        raise SystemExit(f"Missing {assay.upper()} NMF score CSV: {score_path}")
    key = first_existing_column(df, ["group_id", "sample_id", "fish_event_id"])
    if key is None:
        raise SystemExit(f"Cannot join {assay.upper()} NMF scores because manifest lacks group_id/sample_id/fish_event_id.")
    scores = pd.read_csv(score_path, low_memory=False)
    if key not in scores.columns:
        raise SystemExit(f"Cannot join {assay.upper()} NMF scores because {score_path} lacks {key}.")
    score_cols = find_nmf_columns(scores, assay, k)
    if score_cols is None:
        raise SystemExit(f"Could not find {k} {assay.upper()} NMF columns in score CSV: {score_path}")
    rename = {col: f"nmf_{assay}_{i}" for i, col in enumerate(score_cols)}
    scores = scores[[key] + score_cols].rename(columns=rename)
    merged = df.merge(scores, on=key, how="left")
    matched = int(merged[f"nmf_{assay}_0"].notna().sum()) if f"nmf_{assay}_0" in merged.columns else 0
    print(f"Joined {assay.upper()} NMF scores from {score_path}: matched_rows={matched:,}/{len(df):,}", flush=True)
    return merged


def resolve_relative_tile_paths(df: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    if "tile_path" not in df.columns:
        return df
    base = csv_path.resolve().parent
    out = df.copy()

    def resolve_one(value: Any) -> str:
        if pd.isna(value):
            return ""
        text = str(value)
        path = Path(text)
        if path.is_absolute() or path.exists():
            return text
        candidate = base / path
        return str(candidate) if candidate.exists() else text

    out["tile_path"] = out["tile_path"].map(resolve_one)
    return out


def resolve_species(fish_df: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    if args.species_columns_file or args.fish_target_columns_file:
        path = args.species_columns_file or args.fish_target_columns_file
        species = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if species:
            return species
    if args.fish_target_columns:
        return list(args.fish_target_columns)
    presence_candidates = [c for c in fish_df.columns if c.startswith("presence__") or c.startswith("presence_")]
    species = []
    for col in presence_candidates:
        if col == "presence_label":
            continue
        species.append(col.replace("presence__", "", 1).replace("presence_", "", 1))
    if species:
        return sorted(species)
    if "presence_label" in fish_df.columns and "hotspot_label" in fish_df.columns:
        return [args.single_species_name]
    inferred = infer_manifest_target_columns(fish_df)
    if inferred:
        return inferred
    raise SystemExit("Could not infer fish targets. Pass --fish-target-columns-file or provide presence/hotspot labels.")


def infer_manifest_target_columns(fish_df: pd.DataFrame) -> list[str]:
    out = []
    for col in fish_df.columns:
        if col in MANIFEST_NON_TARGET_COLUMNS:
            continue
        if col.startswith(("granite_emb_", "emb_", "ecology_pred_", "NMF", "PC", "phys_")):
            continue
        values = pd.to_numeric(fish_df[col], errors="coerce")
        if values.notna().any():
            out.append(col)
    return out


def attach_fish_label_arrays(
    fish_df: pd.DataFrame,
    species: list[str],
    train_idx: np.ndarray,
    hotspot_quantile: float,
) -> tuple[pd.DataFrame, list[str], list[str], list[dict[str, Any]]]:
    df = fish_df.copy()
    if len(species) == 1 and "presence_label" in df.columns and "hotspot_label" in df.columns:
        return df, ["presence_label"], ["hotspot_label"], [{"species": species[0], "source_column": "presence_label", "hotspot_threshold": math.nan}]
    presence_cols = []
    hotspot_cols = []
    threshold_rows = []
    for name in species:
        presence = first_existing_column(df, [f"presence__{name}", f"presence_{name}", f"{name}_presence"])
        hotspot = first_existing_column(df, [f"hotspot__{name}", f"hotspot_{name}", f"{name}_hotspot"])
        if presence is not None and hotspot is not None:
            threshold_rows.append({"species": name, "source_column": presence, "hotspot_threshold": math.nan})
        elif name in df.columns:
            counts = pd.to_numeric(df[name], errors="coerce")
            valid = counts.notna()
            train_counts = counts.iloc[train_idx]
            train_positive = train_counts[train_counts > 0]
            threshold = float(np.quantile(train_positive.to_numpy(dtype=float), hotspot_quantile)) if len(train_positive) else math.inf
            presence = f"presence__{name}"
            hotspot = f"hotspot__{name}"
            df[presence] = np.where(valid, (counts > 0).astype(float), np.nan)
            df[hotspot] = np.where(valid, (counts >= threshold).astype(float), np.nan)
            threshold_rows.append(
                {
                    "species": name,
                    "source_column": name,
                    "hotspot_quantile": hotspot_quantile,
                    "hotspot_threshold": threshold,
                    "train_positive_n": int(len(train_positive)),
                    "valid_n": int(valid.sum()),
                }
            )
        else:
            raise SystemExit(f"Missing presence/hotspot or count column for fish target '{name}'.")
        presence_cols.append(presence)
        hotspot_cols.append(hotspot)
    return df, presence_cols, hotspot_cols, threshold_rows


def attach_edna_target_arrays(edna_df: pd.DataFrame, k16: int, k18: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    cols16 = resolve_nmf_columns(edna_df, "16s", k16)
    cols18 = resolve_nmf_columns(edna_df, "18s", k18)
    return edna_df, cols16, cols18


def resolve_nmf_columns(df: pd.DataFrame, assay: str, k: int) -> list[str]:
    cols = find_nmf_columns(df, assay, k)
    if cols is not None:
        return cols
    raise SystemExit(f"Could not find {k} {assay.upper()} NMF columns. Tried nmf_{assay}_0.. and NMF1..NMF{k}.")


def find_nmf_columns(df: pd.DataFrame, assay: str, k: int) -> list[str] | None:
    candidates = [f"nmf_{assay}_{i}" for i in range(k)]
    if all(col in df.columns for col in candidates):
        return candidates
    alt = [f"{assay}_nmf_{i}" for i in range(k)]
    if all(col in df.columns for col in alt):
        return alt
    one_based = [f"NMF{i}" for i in range(1, k + 1)]
    if all(col in df.columns for col in one_based):
        return one_based
    return None


def materialize_fish_arrays(
    df: pd.DataFrame,
    transform: FeatureTransform,
    presence_cols: list[str],
    hotspot_cols: list[str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "metadata": transform_features(df, transform),
        "presence": labels_to_array(df, presence_cols),
        "hotspot": labels_to_array(df, hotspot_cols),
        "valid": valid_label_mask(df, presence_cols),
        "dataset_source": df["_dataset_source"].to_numpy(str),
    }
    if args.training_mode == "lora_joint":
        require_columns(df, ["tile_path"], "fish lora_joint")
        data["tile_path"] = df["tile_path"].to_numpy(str)
    else:
        data["embeddings"] = embedding_matrix(df)
    return data


def materialize_edna_arrays(df: pd.DataFrame, transform: FeatureTransform, cols16: list[str], cols18: list[str], args: argparse.Namespace) -> dict[str, Any]:
    data: dict[str, Any] = {
        "metadata": transform_features(df, transform),
        "nmf16": df[cols16].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
        "nmf18": df[cols18].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32),
        "dataset_source": df["_dataset_source"].to_numpy(str),
    }
    if args.training_mode == "lora_joint":
        require_columns(df, ["tile_path"], "eDNA lora_joint")
        data["tile_path"] = df["tile_path"].to_numpy(str)
    else:
        data["embeddings"] = embedding_matrix(df)
    return data


def embedding_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [f"granite_emb_{i}" for i in range(EMBEDDING_DIM)]
    if not all(col in df.columns for col in cols):
        alt = [f"emb_{i}" for i in range(EMBEDDING_DIM)]
        if all(col in df.columns for col in alt):
            cols = alt
        else:
            raise SystemExit("Frozen/two_phase modes require granite_emb_0..granite_emb_511 or emb_0..emb_511 columns.")
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)


def labels_to_array(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0).astype(np.float32)


def valid_label_mask(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    values = df[cols].replace("", np.nan)
    return (~values.isna()).to_numpy(dtype=bool)


def stratified_split_indices(df: pd.DataFrame, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    source = df["_dataset_source"].fillna("unknown").astype(str).to_numpy()
    train = []
    val = []
    for _, idx in group_indices(source).items():
        shuffled = np.asarray(idx, dtype=int)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_fraction))) if len(shuffled) > 1 else 0
        val.extend(shuffled[:n_val].tolist())
        train.extend(shuffled[n_val:].tolist())
    return np.asarray(train, dtype=int), np.asarray(val, dtype=int)


def group_indices(values: np.ndarray) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, value in enumerate(values):
        groups[str(value)].append(i)
    return groups


def shared_gradient_norms(model: JointGraniteEDNAModel, fish_loss: torch.Tensor, edna_loss: torch.Tensor) -> tuple[float, float]:
    layer = model.shared_first_linear()
    fish_loss.backward(retain_graph=True)
    fish_norm = grad_norm(layer.weight)
    model.zero_grad(set_to_none=True)
    edna_loss.backward(retain_graph=True)
    edna_norm = grad_norm(layer.weight)
    model.zero_grad(set_to_none=True)
    return fish_norm, edna_norm


def grad_norm(param: torch.Tensor) -> float:
    if param.grad is None:
        return 0.0
    return float(param.grad.detach().norm(p=2).cpu())


def save_shared_pc1_correlations(
    model: JointGraniteEDNAModel,
    fish_data: dict[str, Any],
    val_idx: np.ndarray,
    fish_df: pd.DataFrame,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    model.eval()
    z_batches = []
    with torch.no_grad():
        for start in range(0, len(val_idx), args.eval_batch_size):
            idx = val_idx[start : start + args.eval_batch_size]
            embeddings, tiles, metadata = fish_inputs_for_indices(fish_data, idx, args, device)
            _, _, z = model.forward_fish(embeddings, tiles, metadata)
            z_batches.append(z.detach().cpu().numpy())
    if not z_batches:
        return
    z = np.concatenate(z_batches, axis=0)
    centered = z - z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = centered @ vt[0]
    rows = []
    for col, label in [("_lat", "lat"), ("_lon", "lon"), ("_dayofyear", "dayofyear"), ("_depth", "depth")]:
        values = pd.to_numeric(fish_df.iloc[val_idx][col], errors="coerce").to_numpy(dtype=np.float64)
        rows.append({"variable": label, "spearman_r": spearman(pc1, values)})
    pd.DataFrame(rows).to_csv(args.output_dir / "shared_pc1_environment_spearman.csv", index=False)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return math.nan
    if stats is not None:
        return float(stats.spearmanr(x[mask], y[mask]).correlation)
    xr = pd.Series(x[mask]).rank().to_numpy()
    yr = pd.Series(y[mask]).rank().to_numpy()
    return float(np.corrcoef(xr, yr)[0, 1])


def inject_lora(backbone: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    inserted = []
    patterns = ("attn", "attention", "qkv", "query", "key", "value")

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and any(pattern in full_name.lower() for pattern in patterns):
                setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                inserted.append(full_name)
            else:
                visit(child, full_name)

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
    block_ids = set()
    for name, _ in backbone.named_modules():
        for regex in regexes:
            match = regex.search(name)
            if match:
                block_ids.add(int(match.group(2)))
    if not block_ids:
        print("WARNING: could not identify Granite transformer block names for --unfreeze-last-n.", flush=True)
        return []
    keep = set(sorted(block_ids)[-last_n:])
    unfrozen = []
    for name, module in backbone.named_modules():
        block_id = None
        for regex in regexes:
            match = regex.search(name)
            if match:
                block_id = int(match.group(2))
                break
        if block_id in keep:
            for param in module.parameters(recurse=False):
                param.requires_grad = True
            unfrozen.append(name)
    return unfrozen


def set_two_phase_trainable(model: JointGraniteEDNAModel, phase: int) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if phase == 1:
        for module in (model.shared_encoder, model.presence_head, model.hotspot_head, model.edna_head_16s, model.edna_head_18s):
            for param in module.parameters():
                param.requires_grad = True
    else:
        for module in (model.presence_head, model.hotspot_head):
            for param in module.parameters():
                param.requires_grad = True


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.to(dtype=values.dtype, device=values.device)
    denom = mask_f.sum().clamp_min(1.0)
    return (values * mask_f).sum() / denom


def save_checkpoint(path: Path, model: JointGraniteEDNAModel, args: argparse.Namespace, species: list[str], score: float, epoch: int) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "species": species,
            "best_val_hotspot_auprc_present_only": score,
            "epoch": epoch,
        },
        path,
    )


def torch_load_checkpoint(path: Path, map_location: torch.device | str):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def write_module_report(out_dir: Path, model: JointGraniteEDNAModel) -> None:
    report = {
        "lora_modules": model.lora_modules,
        "unfrozen_modules": model.unfrozen_modules,
        "trainable_parameter_names": [name for name, param in model.named_parameters() if param.requires_grad],
    }
    write_json(out_dir / "module_report.json", report)


def write_comparison_table(out_dir: Path, summary: dict[str, Any], baseline_csv: Path | None) -> None:
    rows = []
    if baseline_csv and baseline_csv.exists():
        baseline = pd.read_csv(baseline_csv)
        if not baseline.empty:
            latest = baseline.iloc[-1].to_dict()
            rows.append({"run": "frozen_encoder_baseline", **latest})
    rows.append({"run": "best_joint_result", **summary})
    pd.DataFrame(rows).to_csv(out_dir / "baseline_vs_best_joint_result.csv", index=False)


def append_epoch_metrics(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def next_epoch_number(path: Path) -> int:
    if not path.exists():
        return 1
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return 1
    return int(df["epoch"].max()) + 1 if "epoch" in df.columns and not df.empty else 1


def read_existing_best(path: Path) -> float:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return -math.inf
    col = "val_hotspot_auprc_present_only_macro"
    return float(np.nanmax(df[col].to_numpy(float))) if col in df.columns and not df.empty else -math.inf


def feature_transform_to_json(transform: FeatureTransform) -> dict[str, Any]:
    return {
        "numeric_features": transform.numeric_features,
        "categorical_features": transform.categorical_features,
        "numeric_mean": transform.numeric_mean,
        "numeric_std": transform.numeric_std,
        "categories": transform.categories,
        "output_names": transform.output_names,
    }


def write_json(path: Path, payload: Any) -> None:
    serializable = stringify_paths(payload)
    with path.open("w") as f:
        json.dump(serializable, f, indent=2, sort_keys=True)


def stringify_paths(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: stringify_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [stringify_paths(item) for item in value]
    return value


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def first_existing_column(df: pd.DataFrame, names: list[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def date_to_dayofyear(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    out = parsed.dt.dayofyear.astype(float)
    if out.notna().any():
        return out.fillna(float(out.median()))
    return pd.Series(np.nan, index=values.index)


def require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns for {label}: {missing}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else math.nan


def nanmean(values: np.ndarray) -> float:
    return float(np.nanmean(values)) if np.isfinite(values).any() else math.nan


def format_float(value: float) -> str:
    return "nan" if value is None or math.isnan(float(value)) else f"{float(value):.5f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fish-csv", type=Path, nargs="+", required=True, help="Fish CSVs/manifests; pass combined_top10_granite_manifest.csv or separate GF/CRCP/FWC manifests.")
    parser.add_argument("--edna-csv", type=Path, default=None, help="Single eDNA CSV/manifest with both 16S and 18S NMF targets.")
    parser.add_argument("--edna-16s-csv", type=Path, default=None, help="16S eDNA NMF manifest; used with --edna-18s-csv.")
    parser.add_argument("--edna-18s-csv", type=Path, default=None, help="18S eDNA NMF manifest; used with --edna-16s-csv.")
    parser.add_argument("--edna-16s-nmf-csv", type=Path, default=None, help="Optional 16S NMF score CSV joined to the 16S manifest by group_id.")
    parser.add_argument("--edna-18s-nmf-csv", type=Path, default=None, help="Optional 18S NMF score CSV joined to the 18S manifest by group_id.")
    parser.add_argument("--species-columns-file", type=Path, default=None, help="One species/target name per line for multi-species labels.")
    parser.add_argument("--fish-target-columns-file", type=Path, default=None, help="Alias for --species-columns-file, useful with combined_top10_granite_targets.txt.")
    parser.add_argument("--fish-target-columns", nargs="+", default=None, help="Fish abundance/count target columns to use.")
    parser.add_argument("--single-species-name", default="fish_target")
    parser.add_argument("--training-mode", choices=["frozen_encoder", "lora_joint", "two_phase"], default="frozen_encoder")
    parser.add_argument("--shared-dim", type=int, default=256)
    parser.add_argument("--presence-hidden", type=int, default=256)
    parser.add_argument("--hotspot-hidden", type=int, default=64)
    parser.add_argument("--edna-hidden", type=int, default=64)
    parser.add_argument("--dropout-rate", type=float, default=0.2)
    parser.add_argument("--edna-batch-fraction", type=float, default=0.15)
    parser.add_argument("--lambda-presence", type=float, default=1.0)
    parser.add_argument("--lambda-hotspot", type=float, default=1.0)
    parser.add_argument("--lambda-edna-16s", type=float, default=1.0)
    parser.add_argument("--lambda-edna-18s", type=float, default=1.0)
    parser.add_argument("--lambda-edna", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--phase1-epochs", type=int, default=20)
    parser.add_argument("--phase2-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--unfreeze-last-n", type=int, default=2)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--allow-download", action="store_false", dest="local_files_only")
    parser.add_argument("--nmf-k-16s", type=int, default=15)
    parser.add_argument("--nmf-k-18s", type=int, default=15)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-metrics-csv", type=Path, default=None, help="Optional frozen baseline epoch_metrics.csv for comparison output.")
    parser.add_argument("--log-every-steps", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    main()
