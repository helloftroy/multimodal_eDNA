#!/usr/bin/env python3
"""Extract pooled Granite embeddings for fish-paired satellite tiles.

The main output is one zip bundle that is easy to scp back from HPC. It
contains:
  embeddings.npy
  metadata.csv
  pca_scores.csv
  pca_spectrum.csv
  summary.json
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        infer_manifest_target_columns,
        pool_encoder_outputs,
        read_manifest_rows,
    )
except ModuleNotFoundError:
    from fish.train_granite_fish_head import (
        MODEL_NAME,
        build_granite_backbone,
        call_backbone_encoder,
        infer_manifest_target_columns,
        pool_encoder_outputs,
        read_manifest_rows,
    )


DEFAULT_METADATA_COLUMNS = [
    "row_index",
    "fish_event_id",
    "fish_time",
    "fish_lat",
    "fish_lon",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "match_day_gap",
    "match_distance_km",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "tile_path",
]

REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_TILE_SEARCH_DIRS = [
    REPO_DIR / "satellite" / "granite_data" / "tiles",
    REPO_DIR / "satellite" / "granite_data" / "tiles 2",
    REPO_DIR / "satellite" / "granite_data" / "tiles 3",
    REPO_DIR / "satellite" / "granite_data" / "tiles 4",
]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest_rows(args.manifest_csv)
    target_columns = args.target_columns or infer_manifest_target_columns(rows)
    indexed_rows = sample_indexed_rows(rows, args.sample_size, args.seed)
    indexed_rows = resolve_tile_paths(indexed_rows, args.replace_path_prefix, args.tile_search_dir)
    if args.require_tiles:
        before = len(indexed_rows)
        indexed_rows = [(idx, row) for idx, row in indexed_rows if Path(row["tile_path"]).exists()]
        print(f"Rows dropped for missing tile_path: {before - len(indexed_rows):,}", flush=True)
    if not indexed_rows:
        raise SystemExit(missing_tile_message(rows, args.tile_search_dir, args.replace_path_prefix))

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Rows selected: {len(indexed_rows):,}", flush=True)
    print(f"Target columns ({len(target_columns)}): {', '.join(target_columns)}", flush=True)
    print(f"Device: {device}", flush=True)

    backbone, load_summary = build_granite_backbone(args.model_name, args.local_files_only)
    print(load_summary, flush=True)
    backbone.eval().to(device)

    embedding_batches = []
    metadata_rows = []
    with torch.no_grad():
        for start in range(0, len(indexed_rows), args.batch_size):
            batch = indexed_rows[start : start + args.batch_size]
            batch_rows = [row for _, row in batch]
            pixel_values = load_tile_batch(batch_rows, args.nan_fill_value).to(device)
            outputs = call_backbone_encoder(backbone, pixel_values)
            pooled = pool_encoder_outputs(outputs).detach().cpu().numpy().astype(np.float32)
            embedding_batches.append(pooled)
            for original_idx, row in batch:
                metadata_rows.append(metadata_row(original_idx, row, target_columns, args.extra_metadata_columns))
            print(f"Embedded {min(start + args.batch_size, len(indexed_rows)):,}/{len(indexed_rows):,}", flush=True)

    embeddings = np.concatenate(embedding_batches, axis=0).astype(np.float32)
    pca_scores, pca_spectrum = compute_pca(embeddings, args.max_pcs)

    summary = {
        "manifest_csv": str(args.manifest_csv),
        "bundle_path": str(args.out_dir / args.bundle_name),
        "n_rows": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "sample_size_arg": args.sample_size,
        "batch_size": args.batch_size,
        "target_columns": target_columns,
        "model_name": args.model_name,
        "local_files_only": args.local_files_only,
        "device": str(device),
        "nan_fill_value": args.nan_fill_value,
        "max_pcs": args.max_pcs,
    }
    write_bundle(args.out_dir / args.bundle_name, embeddings, metadata_rows, pca_scores, pca_spectrum, summary)
    print(f"Wrote bundle: {args.out_dir / args.bundle_name}", flush=True)


def sample_indexed_rows(rows: list[dict[str, str]], sample_size: int, seed: int) -> list[tuple[int, dict[str, str]]]:
    indexed = list(enumerate(rows))
    if sample_size <= 0 or sample_size >= len(indexed):
        return indexed
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(len(indexed)), sample_size))
    return [indexed[idx] for idx in keep]


def resolve_tile_paths(
    rows: list[tuple[int, dict[str, str]]],
    replacements: list[str],
    tile_search_dirs: list[Path],
) -> list[tuple[int, dict[str, str]]]:
    parsed = []
    for item in replacements:
        if "=" not in item:
            raise SystemExit("--replace-path-prefix values must look like OLD=NEW")
        parsed.append(tuple(item.split("=", 1)))
    resolver = TilePathResolver(tile_search_dirs)
    out = []
    for idx, row in rows:
        row = dict(row)
        path = row.get("tile_path", "")
        for old, new in parsed:
            if path.startswith(old):
                path = new + path[len(old) :]
                break
        row["tile_path"] = str(resolver.resolve(path))
        out.append((idx, row))
    return out


class TilePathResolver:
    def __init__(self, tile_search_dirs: list[Path]) -> None:
        self.tile_search_dirs = [path for path in tile_search_dirs if path.exists()]
        self._basename_index: dict[str, Path] | None = None

    def resolve(self, path_text: str) -> Path:
        path = Path(path_text)
        if path.exists():
            return path
        suffix_match = self.resolve_by_suffix(path)
        if suffix_match is not None:
            return suffix_match
        basename_match = self.basename_index().get(path.name)
        if basename_match is not None:
            return basename_match
        return path

    def resolve_by_suffix(self, path: Path) -> Path | None:
        parts = path.parts
        for marker in ("tiles", "tiles 2", "tiles 3", "tiles 4"):
            if marker not in parts:
                continue
            suffix = Path(*parts[parts.index(marker) + 1 :])
            for root in self.tile_search_dirs:
                candidate = root / suffix
                if candidate.exists():
                    return candidate
        return None

    def basename_index(self) -> dict[str, Path]:
        if self._basename_index is None:
            index: dict[str, Path] = {}
            for root in self.tile_search_dirs:
                for path in root.rglob("*.npz"):
                    index.setdefault(path.name, path)
            self._basename_index = index
        return self._basename_index


def missing_tile_message(rows: list[dict[str, str]], tile_search_dirs: list[Path], replacements: list[str]) -> str:
    searched = [str(path) for path in tile_search_dirs]
    existing = [str(path) for path in tile_search_dirs if path.exists()]
    examples = [row.get("tile_path", "") for row in rows if row.get("tile_path", "")][:5]
    lines = [
        "No usable rows with tile_path values.",
        "Tile search directories:",
        *(f"  - {path}" for path in searched),
        "Existing tile search directories:",
        *(f"  - {path}" for path in existing),
        "Path prefix rewrites:",
        *(f"  - {item}" for item in replacements),
        "Example unresolved manifest tile_path values:",
        *(f"  - {path}" for path in examples),
        "If tiles live outside the repo on HPC, submit with:",
        '  TILE_SEARCH_DIRS="/path/to/tiles:/path/to/tiles 2" sbatch run_extract_granite_edna_physchem_embeddings.sbatch',
    ]
    return "\n".join(lines)


def load_tile_batch(rows: list[dict[str, str]], nan_fill_value: float) -> torch.Tensor:
    arrays = []
    for row in rows:
        with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
            data = z["data"].astype(np.float32)
        arrays.append(np.nan_to_num(data, nan=nan_fill_value, posinf=nan_fill_value, neginf=nan_fill_value))
    return torch.from_numpy(np.stack(arrays, axis=0))


def metadata_row(
    original_idx: int,
    row: dict[str, str],
    target_columns: list[str],
    extra_columns: list[str] | None,
) -> dict[str, str]:
    out = {}
    for col in DEFAULT_METADATA_COLUMNS:
        if col == "row_index":
            out[col] = str(original_idx)
        else:
            out[col] = row.get(col, "")
    for col in extra_columns or []:
        out[col] = row.get(col, "")
    for col in target_columns:
        out[f"target_{col}"] = row.get(col, "")
        out[f"target_{col}_present"] = "1" if parse_float(row.get(col, "")) > 0 else "0"
    return out


def compute_pca(embeddings: np.ndarray, max_pcs: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if max_pcs <= 0:
        return np.empty((embeddings.shape[0], 0), dtype=np.float32), []
    x = embeddings.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(x, full_matrices=False)
    eigenvalues = (singular_values**2) / max(x.shape[0] - 1, 1)
    total = float(eigenvalues.sum())
    ratios = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    limit = min(max_pcs, len(eigenvalues))
    scores = (x @ vt[:limit].T).astype(np.float32)
    cumulative = np.cumsum(ratios)
    spectrum = []
    for idx, (eig, ratio, cum) in enumerate(zip(eigenvalues[:limit], ratios[:limit], cumulative[:limit]), start=1):
        spectrum.append(
            {
                "pc": idx,
                "eigenvalue": float(eig),
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance_ratio": float(cum),
            }
        )
    return scores, spectrum


def write_bundle(
    path: Path,
    embeddings: np.ndarray,
    metadata_rows: list[dict[str, str]],
    pca_scores: np.ndarray,
    pca_spectrum: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", json.dumps(summary, indent=2))
        zf.writestr("metadata.csv", csv_text(metadata_rows))
        zf.writestr("pca_spectrum.csv", csv_text(pca_spectrum))
        if pca_scores.size:
            zf.writestr("pca_scores.csv", pca_scores_csv(pca_scores))
        embedding_buffer = io.BytesIO()
        np.save(embedding_buffer, embeddings)
        zf.writestr("embeddings.npy", embedding_buffer.getvalue())


def csv_text(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def pca_scores_csv(scores: np.ndarray) -> str:
    buffer = io.StringIO()
    fieldnames = [f"embedding_PC{i}" for i in range(1, scores.shape[1] + 1)]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in scores:
        writer.writerow({name: f"{float(value):.8g}" for name, value in zip(fieldnames, row)})
    return buffer.getvalue()


def parse_float(value: str | None) -> float:
    try:
        return float(value or "nan")
    except ValueError:
        return math.nan


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=Path("gf_maxn_top10_granite_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("model_runs/granite_fish_embedding_exports"))
    parser.add_argument("--bundle-name", default="granite_fish_embeddings_bundle.zip")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--sample-size", type=int, default=0, help="Rows to sample. Use 0 for all rows.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-pcs", type=int, default=50)
    parser.add_argument("--target-columns", nargs="+")
    parser.add_argument("--extra-metadata-columns", nargs="+")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device")
    parser.add_argument("--nan-fill-value", type=float, default=0.0)
    parser.add_argument("--replace-path-prefix", action="append", default=[], help="Rewrite tile paths as OLD=NEW. May be repeated.")
    parser.add_argument(
        "--tile-search-dir",
        action="append",
        type=Path,
        default=DEFAULT_TILE_SEARCH_DIRS,
        help="Directory to search when manifest tile_path values are stale. May be repeated.",
    )
    parser.add_argument("--require-tiles", action="store_true", help="Drop rows whose tile_path does not exist after path rewriting.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
