#!/usr/bin/env python3
"""Extract Granite tile embeddings and summarize their variance/PCA spectrum."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

try:
    from train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        pool_encoder_outputs,
    )
except ModuleNotFoundError:
    from fish.train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        pool_encoder_outputs,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(args.manifest_csv)
    rows = sample_rows(rows, args.sample_size, args.seed)
    rows = resolve_tile_paths(rows, args.replace_path_prefix)
    if args.require_tiles:
        rows = [row for row in rows if Path(row["tile_path"]).exists()]
    if not rows:
        raise SystemExit("No rows with usable tile_path values were found.")

    print(f"Rows selected: {len(rows):,}", flush=True)
    print(f"Device: {device}", flush=True)
    backbone, load_summary = build_granite_backbone(args.model_name, args.local_files_only)
    print(load_summary, flush=True)
    backbone.eval().to(device)

    pooled_batches = []
    cls_batches = []
    mean_no_cls_batches = []
    token_position_stats: list[dict[str, float | int]] = []
    metadata_rows = []
    output_shape = None

    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            pixel_values = load_tile_batch(batch_rows, args.nan_fill_value).to(device)
            outputs = call_backbone_encoder(backbone, pixel_values)
            pooled = pool_encoder_outputs(outputs).detach().cpu().numpy().astype(np.float32)
            pooled_batches.append(pooled)

            tensor = encoder_output_tensor(outputs)
            if tensor is not None:
                output_shape = tuple(int(x) for x in tensor.shape)
                if tensor.ndim == 3:
                    tokens = tensor.detach().cpu().numpy().astype(np.float32)
                    cls_batches.append(tokens[:, 0, :])
                    if tokens.shape[1] > 1:
                        mean_no_cls_batches.append(tokens[:, 1:, :].mean(axis=1))
                    token_position_stats.extend(token_variance_rows(tokens, start))

            for row in batch_rows:
                metadata_rows.append(
                    {
                        "fish_event_id": row.get("fish_event_id", ""),
                        "tile_path": row.get("tile_path", ""),
                        "tile_date": row.get("tile_date", ""),
                        "fish_time": row.get("fish_time", ""),
                    }
                )
            print(f"Processed {min(start + args.batch_size, len(rows)):,}/{len(rows):,}", flush=True)

    pooled_embeddings = np.concatenate(pooled_batches, axis=0)
    save_embedding_outputs(args.out_dir, "pooled", pooled_embeddings, metadata_rows, args.max_pcs)
    if cls_batches:
        save_embedding_outputs(args.out_dir, "cls_token", np.concatenate(cls_batches, axis=0), metadata_rows, args.max_pcs)
    if mean_no_cls_batches:
        save_embedding_outputs(args.out_dir, "mean_non_cls_tokens", np.concatenate(mean_no_cls_batches, axis=0), metadata_rows, args.max_pcs)
    if token_position_stats:
        write_csv(args.out_dir / "token_position_variance.csv", token_position_stats)

    summary = {
        "manifest_csv": str(args.manifest_csv),
        "sample_size": len(rows),
        "batch_size": args.batch_size,
        "model_name": args.model_name,
        "local_files_only": args.local_files_only,
        "device": str(device),
        "pooled_embedding_shape": list(pooled_embeddings.shape),
        "raw_encoder_output_shape_last_batch": list(output_shape) if output_shape is not None else None,
    }
    with (args.out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote diagnostics: {args.out_dir}", flush=True)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No rows found in manifest: {path}")
    if "tile_path" not in rows[0]:
        raise SystemExit(f"Manifest must contain tile_path: {path}")
    return rows


def sample_rows(rows: list[dict[str, str]], sample_size: int, seed: int) -> list[dict[str, str]]:
    if sample_size <= 0 or sample_size >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), sample_size))
    return [rows[idx] for idx in indices]


def resolve_tile_paths(rows: list[dict[str, str]], replacements: list[str]) -> list[dict[str, str]]:
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        old, new = item.split("=", 1)
        parsed.append((old, new))

    out = []
    for row in rows:
        row = dict(row)
        path = row["tile_path"]
        for old, new in parsed:
            if path.startswith(old):
                path = new + path[len(old) :]
                break
        row["tile_path"] = path
        out.append(row)
    return out


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        path = Path(row["tile_path"])
        with np.load(path, allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        data = np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value)
        arrays.append(data)
    return torch.from_numpy(np.stack(arrays, axis=0))


def encoder_output_tensor(outputs) -> torch.Tensor | None:
    if isinstance(outputs, dict):
        for key in ("last_hidden_state", "features", "x", "out"):
            value = outputs.get(key)
            if isinstance(value, torch.Tensor):
                return value
        for value in outputs.values():
            if isinstance(value, torch.Tensor):
                return value
        return None
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)):
        for value in reversed(outputs):
            if isinstance(value, torch.Tensor):
                return value
        return None
    return outputs if isinstance(outputs, torch.Tensor) else None


def token_variance_rows(tokens: np.ndarray, row_offset: int) -> list[dict[str, float | int]]:
    # tokens shape: batch, token_position, channels
    rows = []
    token_var = tokens.var(axis=0)
    token_norm = np.linalg.norm(tokens, axis=2)
    for token_idx in range(tokens.shape[1]):
        rows.append(
            {
                "batch_row_offset": row_offset,
                "token_index": token_idx,
                "mean_channel_variance": float(token_var[token_idx].mean()),
                "median_channel_variance": float(np.median(token_var[token_idx])),
                "mean_token_norm": float(token_norm[:, token_idx].mean()),
                "std_token_norm": float(token_norm[:, token_idx].std()),
            }
        )
    return rows


def save_embedding_outputs(
    out_dir: Path,
    name: str,
    embeddings: np.ndarray,
    metadata_rows: list[dict[str, str]],
    max_pcs: int,
) -> None:
    np.save(out_dir / f"{name}_embeddings.npy", embeddings)
    spectrum, scores, loadings = pca_spectrum(embeddings, max_pcs)
    write_csv(out_dir / f"{name}_pca_spectrum.csv", spectrum)
    np.save(out_dir / f"{name}_pca_scores.npy", scores)
    np.save(out_dir / f"{name}_pca_loadings.npy", loadings)
    write_embedding_summary(out_dir / f"{name}_variance_summary.json", embeddings, spectrum)
    write_embedding_metadata(out_dir / f"{name}_embedding_rows.csv", metadata_rows)


def pca_spectrum(embeddings: np.ndarray, max_pcs: int):
    x = embeddings.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(x, full_matrices=False)
    eigenvalues = (singular_values ** 2) / max(x.shape[0] - 1, 1)
    total = float(eigenvalues.sum())
    ratios = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    limit = min(max_pcs, len(eigenvalues))
    scores = x @ vt[:limit].T
    loadings = vt[:limit]
    cumulative = np.cumsum(ratios)
    rows = []
    for idx, (eig, ratio, cum) in enumerate(zip(eigenvalues[:limit], ratios[:limit], cumulative[:limit]), start=1):
        rows.append(
            {
                "pc": idx,
                "eigenvalue": float(eig),
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance_ratio": float(cum),
            }
        )
    return rows, scores.astype(np.float32), loadings.astype(np.float32)


def write_embedding_summary(path: Path, embeddings: np.ndarray, spectrum: list[dict[str, float | int]]) -> None:
    variance_by_dim = embeddings.var(axis=0)
    ratios = np.array([float(row["explained_variance_ratio"]) for row in spectrum], dtype=np.float64)
    summary = {
        "n_samples": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "mean_dimension_variance": float(variance_by_dim.mean()),
        "median_dimension_variance": float(np.median(variance_by_dim)),
        "zero_variance_dimensions": int((variance_by_dim <= 1e-12).sum()),
        "pc1_explained_variance_ratio": float(ratios[0]) if len(ratios) else math.nan,
        "pc10_cumulative_explained_variance_ratio": cumulative_at(ratios, 10),
        "pc20_cumulative_explained_variance_ratio": cumulative_at(ratios, 20),
        "participation_ratio_effective_rank": participation_ratio(ratios),
    }
    with path.open("w") as f:
        json.dump(summary, f, indent=2)


def cumulative_at(ratios: np.ndarray, n: int) -> float:
    if len(ratios) == 0:
        return math.nan
    return float(ratios[: min(n, len(ratios))].sum())


def participation_ratio(ratios: np.ndarray) -> float:
    denom = float(np.sum(ratios ** 2))
    return math.nan if denom == 0.0 else float(1.0 / denom)


def write_embedding_metadata(path: Path, rows: list[dict[str, str]]) -> None:
    write_csv(path, rows)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=Path("gf_maxn_top10_granite_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("model_runs/granite_embedding_diagnostics"))
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-pcs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[], help="Rewrite tile paths as OLD=NEW. May be repeated.")
    parser.add_argument("--require-tiles", action="store_true", help="Drop sampled rows whose tile_path does not exist after path rewriting.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
