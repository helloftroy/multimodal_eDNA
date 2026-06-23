#!/usr/bin/env python3
"""Train/test fish bin heads across Granite MAE continued-pretraining checkpoints."""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path


SUMMARY_KEYS = [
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


def main() -> None:
    args = parse_args()
    checkpoints = discover_checkpoints(args.checkpoint_dir, args.checkpoint_glob)
    if args.include_base_model:
        checkpoints = [None] + checkpoints
    if not checkpoints:
        raise SystemExit("No checkpoints found.")

    print(f"Checkpoint runs discovered: {len(checkpoints):,}", flush=True)
    for checkpoint in checkpoints:
        print(f"  {checkpoint_label(checkpoint)}: {checkpoint or 'HF base model'}", flush=True)

    summaries = []
    for checkpoint in checkpoints:
        label = checkpoint_label(checkpoint)
        print(f"\n\n######## CHECKPOINT_BIN_RUN_BEGIN {label} ########", flush=True)
        metrics = run_one_checkpoint(args, checkpoint, label)
        summary = aggregate_metrics(label, checkpoint, metrics)
        summaries.append(summary)
        print(f"######## CHECKPOINT_BIN_RUN_END {label} ########\n", flush=True)

    print_summary_table(summaries)


def run_one_checkpoint(args: argparse.Namespace, checkpoint: Path | None, label: str) -> list[dict[str, str]]:
    out_dir = args.out_dir / label
    cmd = [
        args.python_bin,
        "train_granite_fish_bins.py",
        "--manifest-csv",
        str(args.manifest_csv),
        "--out-dir",
        str(out_dir),
        "--model-name",
        args.model_name,
        "--feature-mode",
        args.feature_mode,
        "--model-structure",
        args.model_structure,
        "--ordinal-loss",
        args.ordinal_loss,
        "--hierarchical-training-mode",
        args.hierarchical_training_mode,
        "--presence-epochs",
        str(args.presence_epochs),
        "--hotspot-epochs",
        str(args.hotspot_epochs),
        "--hotspot-quantile",
        str(args.hotspot_quantile),
        "--hotspot-loss-weight",
        str(args.hotspot_loss_weight),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--hidden-dim",
        str(args.hidden_dim),
        "--head-architecture",
        args.head_architecture,
        "--dropout",
        str(args.dropout),
        "--label-smoothing",
        str(args.label_smoothing),
        "--val-fraction",
        str(args.val_fraction),
        "--test-fraction",
        str(args.test_fraction),
        "--nan-fill-value",
        str(args.nan_fill_value),
        "--metadata-hidden-dim",
        str(args.metadata_hidden_dim),
        "--metadata-embedding-dim",
        str(args.metadata_embedding_dim),
        "--pooling-mode",
        args.pooling_mode,
        "--num-spatial-tokens",
        str(args.num_spatial_tokens),
        "--seed",
        str(args.seed),
    ]
    if args.local_files_only:
        cmd.append("--local-files-only")
    if args.train_backbone:
        cmd.append("--train-backbone")
    if args.save_artifacts:
        cmd.append("--save-artifacts")
    if args.shared_head_hidden_dim > 0:
        cmd.extend(["--shared-head-hidden-dim", str(args.shared_head_hidden_dim)])
    if args.metadata_features:
        cmd.extend(["--metadata-features", *args.metadata_features])
    if checkpoint is not None:
        cmd.extend(["--backbone-checkpoint", str(checkpoint)])
    if args.wandb:
        cmd.extend(
            [
                "--wandb",
                "--wandb-entity",
                args.wandb_entity,
                "--wandb-project",
                args.wandb_project,
                "--wandb-mode",
                args.wandb_mode,
                "--wandb-run-name",
                label,
                "--wandb-group",
                args.wandb_group or f"mae_checkpoint_bins_{args.model_structure}_{args.ordinal_loss}_{args.feature_mode}",
            ]
        )
        if args.wandb_tags:
            cmd.extend(["--wandb-tags", *args.wandb_tags])

    print("Command: " + " ".join(cmd), flush=True)
    metrics = []
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("FINAL_BIN_METRIC"):
            metrics.append(parse_final_metric_line(line))
    return_code = process.wait()
    if return_code != 0:
        raise SystemExit(f"Checkpoint run failed for {label} with exit code {return_code}.")
    if not metrics:
        raise SystemExit(f"No FINAL_BIN_METRIC lines were found for {label}.")
    return metrics


def discover_checkpoints(checkpoint_dirs: list[Path], pattern: str) -> list[Path]:
    checkpoints = []
    for checkpoint_dir in checkpoint_dirs:
        if not checkpoint_dir.exists():
            print(f"Skipping missing checkpoint dir: {checkpoint_dir}", flush=True)
            continue
        checkpoints.extend(path for path in checkpoint_dir.glob(pattern) if path.is_file())
    return sorted(set(checkpoints), key=checkpoint_sort_key)


def checkpoint_sort_key(path: Path):
    match = re.search(r"step(\d+)", path.name)
    step = int(match.group(1)) if match else math.inf
    return (str(path.parent), step, path.name)


def checkpoint_label(path: Path | None) -> str:
    if path is None:
        return "hf_base"
    parent = sanitize_label(path.parent.name)
    stem = sanitize_label(path.stem.replace("checkpoint_", ""))
    return f"{parent}_{stem}"


def sanitize_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def parse_final_metric_line(line: str) -> dict[str, str]:
    row = {}
    for part in line.strip().split("\t")[1:]:
        if "=" in part:
            key, value = part.split("=", 1)
            row[key] = value
    return row


def aggregate_metrics(label: str, checkpoint: Path | None, metrics: list[dict[str, str]]) -> dict[str, object]:
    out: dict[str, object] = {
        "model": label,
        "checkpoint": str(checkpoint) if checkpoint is not None else "HF base model",
        "targets": len({row.get("target") for row in metrics}),
    }
    for split in ("val", "test"):
        rows = [row for row in metrics if row.get("split") == split]
        for key in (
            "presence_prevalence",
            "presence_auroc",
            "presence_auprc",
            "hotspot_prevalence_present_only",
            "hotspot_auprc_present_only",
            "bin_accuracy",
        ):
            out[f"{split}_{key}"] = mean_float(row.get(key) for row in rows)
    return out


def mean_float(values) -> float:
    parsed = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            parsed.append(number)
    return float(sum(parsed) / len(parsed)) if parsed else math.nan


def print_summary_table(rows: list[dict[str, object]]) -> None:
    print("\n\n=== Granite MAE Checkpoint Fish Bin Summary ===", flush=True)
    columns = ["model", "targets", *SUMMARY_KEYS, "checkpoint"]
    print(",".join(columns), flush=True)
    for row in rows:
        print(",".join(format_value(row.get(col)) for col in columns), flush=True)


def format_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if not math.isfinite(value) else f"{value:.4f}"
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint-glob", default="checkpoint_step*.pt")
    parser.add_argument("--include-base-model", action="store_true")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--manifest-csv", type=Path, default=Path("gf_maxn_top10_granite_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("model_runs/granite_mae_checkpoint_bins"))
    parser.add_argument("--model-name", default="ibm-granite/granite-geospatial-ocean")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--feature-mode", choices=["satellite", "metadata", "all"], default="all")
    parser.add_argument("--model-structure", choices=["single", "hierarchical"], default="single")
    parser.add_argument("--ordinal-loss", choices=["ce", "coral"], default="ce")
    parser.add_argument("--hierarchical-training-mode", choices=["joint", "presence_then_hotspot"], default="joint")
    parser.add_argument("--presence-epochs", type=int, default=0)
    parser.add_argument("--hotspot-epochs", type=int, default=0)
    parser.add_argument("--hotspot-quantile", type=float, default=0.75)
    parser.add_argument("--hotspot-loss-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--head-architecture", choices=["original", "small", "linear"], default="original")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--metadata-features", nargs="+")
    parser.add_argument("--metadata-hidden-dim", type=int, default=64)
    parser.add_argument("--metadata-embedding-dim", type=int, default=64)
    parser.add_argument("--pooling-mode", choices=["mean", "cls", "attention", "spatial_tokens"], default="mean")
    parser.add_argument("--num-spatial-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-backbone", action="store_true")
    parser.add_argument("--shared-head-hidden-dim", type=int, default=0)
    parser.add_argument("--save-artifacts", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging for each child train_granite_fish_bins.py run.")
    parser.add_argument("--wandb-entity", default="parkmhelen-national-oceanic-and-atmospheric-administration")
    parser.add_argument("--wandb-project", default="granite-fish-bins")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline")
    parser.add_argument("--wandb-group", default="")
    parser.add_argument("--wandb-tags", nargs="+")
    return parser.parse_args()


if __name__ == "__main__":
    main()
