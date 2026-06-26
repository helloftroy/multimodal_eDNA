#!/usr/bin/env python3
"""Fine-tune a fish abundance head on top of Granite Geospatial Ocean.

The safest input is a manifest with one row per fish event and a ``tile_path``
column pointing to a Granite-ready .npz tile from satellite/extract_tiles.py.
The script can also build that matched table at startup from supported raw fish
CSVs, including the Gulf Florida wide MAXN table:

  fish/GF_maxn_1624_061226.csv

Raw fish CSV mode matches each fish event to the nearest satellite tile within
the requested time/distance window. Targets are trained in log1p abundance space
by default. Predictions saved by this script are also in transformed space unless
converted after inference.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import importlib
import math
import os
import random
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

MODEL_NAME = "ibm-granite/granite-geospatial-ocean"
BACKBONE_NAME = "prithvi_eo_tiny"
BACKBONE_EMBED_DIM = 512
DEFAULT_METADATA_FEATURES = [
    "fish_lat",
    "fish_lon",
    "tile_lat",
    "tile_lon",
    "match_day_gap",
    "match_distance_km",
    "fish_month_sin",
    "fish_month_cos",
    "tile_month_sin",
    "tile_month_cos",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
]
MANIFEST_NON_TARGET_COLUMNS = {
    "tile_path",
    "tile_date",
    "tile_lat",
    "tile_lon",
    "fish_event_id",
    "fish_time",
    "fish_lat",
    "fish_lon",
    "match_day_gap",
    "match_distance_km",
    "distance_to_shore_km",
    "log10_distance_to_shore_km",
    "ocean_depth_m",
    "log10_ocean_depth_m",
    "region",
    "sub_region",
    "gear",
    "source_dataset",
    "LAB",
    "REFERENCE",
}
DEFAULT_TARGET_COLUMNS = ["masked_goby", "bluehead", "bicolor_damselfish"]
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "crcp_top3_fish_tile_manifest.csv"
DEFAULT_TILES_DIRS = [
    Path(__file__).resolve().parents[1] / "satellite" / "granite_data" / "tiles",
    Path(__file__).resolve().parents[1] / "satellite" / "granite_data" / "tiles 2",
    Path(__file__).resolve().parents[1] / "satellite" / "granite_data" / "tiles 3",
    Path(__file__).resolve().parents[1] / "satellite" / "granite_data" / "tiles 4",
]
GF_METADATA_COLUMNS = {"LAB", "REFERENCE", "YEAR", "MONTH", "LAT_DD", "LON_DD"}
CRCP_DEFAULT_SPECIES = [
    ("Coryphopterus personatus", "masked_goby"),
    ("Thalassoma bifasciatum", "bluehead"),
    ("Stegastes partitus", "bicolor_damselfish"),
]
FWC_FIM_DEFAULT_SPECIES = [
    ("Eucinostomus spp.", "eucinostomus"),
    ("Lagodon rhomboides", "pinfish"),
    ("Callinectes sapidus", "blue_crab"),
]


@dataclass
class Batch:
    pixel_values: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True)
class Tile:
    path: Path
    date: datetime
    lat: float
    lon: float


@dataclass
class FishEvent:
    event_id: str
    time: datetime
    lat: float
    lon: float
    targets: dict[str, float]
    metadata: dict[str, str]


class FishTileDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        target_columns: list[str],
        target_transform: str,
        nan_fill_value: float,
        metadata_features: list[str] | None = None,
    ) -> None:
        self.rows = rows
        self.target_columns = target_columns
        self.target_transform = target_transform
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
        tile_path = Path(row["tile_path"])
        with np.load(tile_path, allow_pickle=False) as z:
            data = z["data"].astype(np.float32)

        data = np.nan_to_num(data, nan=self.nan_fill_value, posinf=self.nan_fill_value, neginf=self.nan_fill_value)
        targets = np.array([float(row[col] or 0.0) for col in self.target_columns], dtype=np.float32)
        if self.target_transform == "log1p":
            targets = np.log1p(np.maximum(targets, 0.0))
        if self.metadata_features:
            metadata = metadata_vector(row, self.metadata_features, self.metadata_mean, self.metadata_std)
            return torch.from_numpy(data), torch.from_numpy(metadata), torch.from_numpy(targets)
        return torch.from_numpy(data), torch.from_numpy(targets)

    def set_metadata_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.metadata_mean = mean.astype(np.float32)
        self.metadata_std = std.astype(np.float32)


class GraniteFishRegressor(nn.Module):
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


def build_granite_backbone(model_name: str, local_files_only: bool) -> tuple[nn.Module, str]:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to locate the Granite checkpoint. Install with:\n"
            "  pip install huggingface_hub"
    ) from exc

    backbone_registry = import_backbone_registry()
    try:
        snapshot_dir = Path(snapshot_download(model_name, local_files_only=local_files_only))
    except Exception as exc:
        if local_files_only:
            raise RuntimeError(
                "Granite model snapshot was not found in the local Hugging Face cache. "
                "Run fish/run_granite_cache_model.sbatch on an internet-enabled/service node first, "
                "or set HF_HOME to the cache directory used when downloading the model. "
                f"Current HF_HOME={os.environ.get('HF_HOME', '<unset>')}."
            ) from exc
        raise
    checkpoint_path = snapshot_dir / "checkpoint.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Expected Granite checkpoint not found: {checkpoint_path}")

    backbone = backbone_registry.build(
        BACKBONE_NAME,
        pretrained=False,
        bands=list(range(17)),
        in_chans=17,
        num_frames=1,
        img_size=(42, 42),
        patch_size=(1, 2, 2),
        embed_dim=BACKBONE_EMBED_DIM,
        depth=12,
        num_heads=8,
        mlp_ratio=4,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    raw_state = extract_state_dict(checkpoint)
    model_state = backbone.state_dict()
    loadable_state, skipped_details = filter_encoder_state_dict(raw_state, model_state)
    skipped = len(skipped_details)
    missing_model_keys = sorted(key for key in model_state if key not in loadable_state)
    if not loadable_state:
        raise RuntimeError(
            "No checkpoint tensors matched the TerraTorch backbone. "
            "Check checkpoint key prefixes and backbone configuration."
        )
    incompatible = backbone.load_state_dict(loadable_state, strict=False)
    summary = (
        "Loaded Granite encoder checkpoint "
        f"from {checkpoint_path}; loaded_tensors={len(loadable_state):,}, "
        f"skipped_tensors={skipped:,}, missing_keys={len(incompatible.missing_keys):,}, "
        f"unexpected_keys={len(incompatible.unexpected_keys):,}"
    )
    if skipped_details:
        skipped_lines = "\n".join(f"  - {key}: {reason}" for key, reason in skipped_details)
        summary = f"{summary}\nSkipped raw checkpoint keys ({len(skipped_details):,}):\n{skipped_lines}"
    missing_lines = "\n".join(f"  - {key}" for key in missing_model_keys) if missing_model_keys else "  <none>"
    summary = f"{summary}\nMissing model keys after checkpoint matching ({len(missing_model_keys):,}):\n{missing_lines}"
    return backbone, summary


def import_backbone_registry():
    try:
        importlib.import_module("terratorch.models.backbones")
    except ImportError:
        pass

    candidates = [
        "terratorch.registry",
        "terratorch.models.registry",
        "terratorch.models.backbones",
        "terratorch.models.backbones.registry",
    ]
    errors = []
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
            continue
        registry = getattr(module, "BACKBONE_REGISTRY", None)
        if registry is not None:
            return registry
    raise SystemExit(
        "Could not import TerraTorch BACKBONE_REGISTRY. Install TerraTorch and check its registry path.\n"
        + "\n".join(errors)
    )


def extract_state_dict(checkpoint) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict", "checkpoint"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise ValueError("Could not find a tensor state_dict inside checkpoint.pt")


def filter_encoder_state_dict(
    raw_state: dict[str, torch.Tensor],
    model_state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[tuple[str, str]]]:
    decoder_markers = (
        "decoder",
        "mask_token",
        "pred",
        "head",
        "norm_pix_loss",
    )
    loadable = {}
    skipped = []

    for raw_key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            skipped.append((raw_key, f"non-tensor value ({type(value).__name__})"))
            continue
        if any(marker in raw_key for marker in decoder_markers):
            skipped.append((raw_key, "decoder/head/mask tensor"))
            continue

        matched_key = None
        shape_mismatch = []
        for candidate in checkpoint_key_variants(raw_key):
            if candidate in model_state:
                if model_state[candidate].shape == value.shape:
                    matched_key = candidate
                    break
                shape_mismatch.append(
                    f"{candidate}: checkpoint {tuple(value.shape)} != model {tuple(model_state[candidate].shape)}"
                )
        if matched_key is None:
            reason = "; ".join(shape_mismatch) if shape_mismatch else "no matching encoder key"
            skipped.append((raw_key, reason))
            continue
        loadable[matched_key] = value

    return loadable, skipped


def checkpoint_key_variants(raw_key: str) -> list[str]:
    variants = []
    queue = [raw_key]
    removable_prefixes = ("module.", "model.", "backbone.", "encoder.")
    while queue:
        key = queue.pop(0)
        if key not in variants:
            variants.append(key)
        for prefix in removable_prefixes:
            if key.startswith(prefix):
                queue.append(key.removeprefix(prefix))
    return variants


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    rows, target_columns = load_training_rows(args)
    if args.prepare_only:
        print("Prepared training rows; exiting before model training because --prepare-only was set.")
        return

    metadata_features = resolve_metadata_features(args, rows)
    if metadata_features:
        print(f"Metadata branch enabled with {len(metadata_features)} features: {', '.join(metadata_features)}", flush=True)
    dataset = FishTileDataset(rows, target_columns, args.target_transform, args.nan_fill_value, metadata_features)
    train_ds, val_ds = split_dataset(dataset, args.val_fraction, args.seed)
    if metadata_features:
        metadata_mean, metadata_std = compute_metadata_normalization(rows, train_ds.indices, metadata_features)
        dataset.set_metadata_normalization(metadata_mean, metadata_std)
        print_metadata_normalization(metadata_features, metadata_mean, metadata_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = GraniteFishRegressor(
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
    loss_fn = nn.SmoothL1Loss()

    best_val = math.inf
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows: list[dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_preds, val_targets = evaluate(model, val_loader, loss_fn, device)
        epoch_metrics = regression_metrics(
            val_targets,
            val_preds,
            target_columns,
            epoch=epoch,
            split="val",
            target_transform=args.target_transform,
        )
        metrics_rows.extend(epoch_metrics)
        mean_log_r2 = mean_metric(epoch_metrics, "r2", space="transformed")
        mean_raw_r2 = mean_metric(epoch_metrics, "r2", space="raw")
        mean_log_rmse = mean_metric(epoch_metrics, "rmse", space="transformed")
        print(
            f"epoch {epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"val_r2_log={format_metric(mean_log_r2)} val_r2_raw={format_metric(mean_raw_r2)} "
            f"val_rmse_log={format_metric(mean_log_rmse)}",
            flush=True,
        )
        write_metrics_csv(args.out_dir / "validation_metrics_by_epoch.csv", metrics_rows)
        write_prediction_csv(
            args.out_dir / "validation_predictions_last.csv",
            val_ds,
            rows,
            target_columns,
            val_targets,
            val_preds,
            args.target_transform,
        )

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, args, args.out_dir / "best_fish_head.pt", val_loss, epoch, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
            print_metrics_table(epoch_metrics, title=f"Best validation metrics at epoch {epoch:03d}")
            write_prediction_csv(
                args.out_dir / "validation_predictions_best.csv",
                val_ds,
                rows,
                target_columns,
                val_targets,
                val_preds,
                args.target_transform,
            )

        if epoch == args.epochs:
            print_metrics_table(epoch_metrics, title=f"Final validation metrics at epoch {epoch:03d}")

    save_checkpoint(model, args, args.out_dir / "last_fish_head.pt", best_val, args.epochs, target_columns, metadata_features, dataset.metadata_mean, dataset.metadata_std)
    print(f"Best validation loss: {best_val:.5f}")
    print(f"Checkpoints: {args.out_dir}")


def load_training_rows(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[str]]:
    target_columns_file = read_target_columns_file(getattr(args, "target_columns_file", None))
    if args.fish_csv:
        rows, target_columns = build_manifest_from_fish_csv(args)
        if target_columns_file:
            target_columns = target_columns_file
    else:
        rows = read_manifest_rows(args.manifest_csv)
        target_columns = target_columns_file or args.target_columns or infer_manifest_target_columns(rows)

    if args.matched_manifest_csv:
        write_manifest(rows, args.matched_manifest_csv)
        print(f"Wrote matched manifest: {args.matched_manifest_csv}")

    print(f"Matched training rows: {len(rows):,}")
    print(f"Target columns ({len(target_columns)}): {', '.join(target_columns)}")
    if not args.skip_sst_summary:
        summarize_matched_tile_sst(rows)
    return rows, target_columns


def read_target_columns_file(path: Path | None) -> list[str]:
    if path is None:
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def read_manifest_rows(path: Path) -> list[dict[str, str]]:
    rows = []
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in manifest: {path}")
    if "tile_path" not in rows[0]:
        raise ValueError(f"Manifest must contain a tile_path column: {path}")
    return rows


def infer_manifest_target_columns(rows: list[dict[str, str]]) -> list[str]:
    header = list(rows[0])

    candidates = []
    for col in header:
        if col in MANIFEST_NON_TARGET_COLUMNS or col.endswith("_present") or col.startswith("ecology_pred_"):
            continue
        if all(is_float(row.get(col, "")) for row in rows[: min(len(rows), 50)]):
            candidates.append(col)
    if not candidates:
        raise ValueError("Could not infer target columns; pass --target-columns.")
    return candidates


def build_manifest_from_fish_csv(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[str]]:
    with args.fish_csv.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []

    dataset_type = args.dataset_type
    if dataset_type == "auto":
        dataset_type = infer_fish_csv_type(header)

    if dataset_type == "manifest":
        rows = read_manifest_rows(args.fish_csv)
        return rows, args.target_columns or infer_manifest_target_columns(rows)
    if dataset_type == "gf_maxn":
        events, target_columns = load_gf_maxn_events(args.fish_csv, args)
    elif dataset_type == "fwc_fim":
        events, target_columns = load_fwc_fim_events(args.fish_csv, args)
    elif dataset_type == "crcp_long":
        events, target_columns = load_crcp_long_events(args.fish_csv, args)
    else:
        raise ValueError(f"Unsupported --dataset-type for --fish-csv: {dataset_type}")

    tiles_dirs = args.tiles_dir or [p for p in DEFAULT_TILES_DIRS if p.exists()]
    tiles = load_tiles(tiles_dirs, progress_every=args.tile_progress_every)
    if not tiles:
        raise ValueError(f"No .npz tiles found under: {', '.join(str(p) for p in tiles_dirs)}")
    rows = match_events_to_tiles(events, index_tiles_by_day(tiles), args.max_days, args.max_km, target_columns)
    if not rows:
        raise ValueError("No fish events matched to satellite tiles. Try larger --max-days or --max-km.")
    print(f"Tiles loaded: {len(tiles):,}")
    print(f"Fish events loaded: {len(events):,}")
    return rows, target_columns


def infer_fish_csv_type(header: list[str]) -> str:
    header_set = set(header)
    if "tile_path" in header_set:
        return "manifest"
    if GF_METADATA_COLUMNS.issubset(header_set):
        return "gf_maxn"
    if {"Sampling_Date_UTC", "Latitude", "Longitude", "Scientificname", "TotalNum", "Reference"}.issubset(header_set):
        return "fwc_fim"
    if {"time", "latitude", "longitude", "SCIENTIFIC_NAME", "NUM"}.issubset(header_set):
        return "crcp_long"
    raise ValueError("Could not infer fish CSV type; pass --dataset-type.")


def load_gf_maxn_events(path: Path, args: argparse.Namespace) -> tuple[list[FishEvent], list[str]]:
    with path.open(newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No GF MAXN rows found in {path}")

    species_columns = [col for col in rows[0] if col not in GF_METADATA_COLUMNS]
    nonzero_species = [
        col for col in species_columns
        if sum(parse_float(row.get(col, "0")) for row in rows) > 0
    ]
    target_columns = args.target_columns or top_species_columns(rows, nonzero_species, args.top_n_species)

    events = []
    for row in rows:
        try:
            year = int(float(row[args.year_column]))
            month = int(float(row[args.month_column]))
            lat = float(row[args.lat_column])
            lon = float(row[args.lon_column])
        except (KeyError, ValueError):
            continue
        event_time = datetime(year, month, 15, tzinfo=timezone.utc)
        targets = {col: parse_float(row.get(col, "0")) for col in target_columns}
        event_id = row.get(args.event_id_column, "") or f"{year:04d}{month:02d}_{lat:.5f}_{lon:.5f}"
        metadata = {
            "LAB": row.get("LAB", ""),
            "REFERENCE": row.get("REFERENCE", ""),
        }
        events.append(FishEvent(event_id=event_id, time=event_time, lat=lat, lon=lon, targets=targets, metadata=metadata))
    return events, target_columns


def top_species_columns(rows: list[dict[str, str]], species_columns: list[str], top_n: int) -> list[str]:
    scores = []
    for col in species_columns:
        present = 0
        total = 0.0
        for row in rows:
            value = parse_float(row.get(col, "0"))
            present += int(value > 0)
            total += value
        scores.append((present, total, col))
    scores.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [col for _, _, col in scores[:top_n]]


def top_long_species_pairs(
    path: Path,
    species_column: str,
    count_column: str,
    event_columns: list[str],
    top_n: int,
) -> list[tuple[str, str]]:
    by_species: dict[str, dict[str, Any]] = {}
    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            species = row.get(species_column, "").strip()
            if not species:
                continue
            try:
                count = parse_float(row.get(count_column, "0"))
            except ValueError:
                continue
            event_id = "|".join(row.get(col, "") for col in event_columns)
            stats = by_species.setdefault(species, {"events": set(), "total": 0.0})
            if count > 0:
                stats["events"].add(event_id)
                stats["total"] += count
    scored = [
        (len(stats["events"]), float(stats["total"]), species)
        for species, stats in by_species.items()
        if stats["total"] > 0
    ]
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [(species, sanitize_target_name(species)) for _, _, species in scored[:top_n]]


def load_crcp_long_events(path: Path, args: argparse.Namespace) -> tuple[list[FishEvent], list[str]]:
    species_pairs = CRCP_DEFAULT_SPECIES
    if args.target_columns:
        species_pairs = [(name, sanitize_target_name(name)) for name in args.target_columns]
    elif args.top_n_species and args.top_n_species != len(CRCP_DEFAULT_SPECIES):
        species_pairs = top_long_species_pairs(
            path,
            species_column="SCIENTIFIC_NAME",
            count_column="NUM",
            event_columns=["time", "latitude", "longitude", "PRIMARY_SAMPLE_UNIT", "STATION_NR"],
            top_n=args.top_n_species,
        )
    species_to_target = dict(species_pairs)
    target_columns = [target for _, target in species_pairs]
    by_key: dict[tuple[str, str, str, str, str], FishEvent] = {}

    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("time") == "UTC" or row.get("latitude") == "degrees_north":
                continue
            try:
                event_time = parse_utc(row["time"])
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                num = parse_float(row.get("NUM", "0"))
            except (KeyError, ValueError):
                continue

            key = (
                row["time"],
                f"{lat:.6f}",
                f"{lon:.6f}",
                row.get("PRIMARY_SAMPLE_UNIT", ""),
                row.get("STATION_NR", ""),
            )
            event = by_key.get(key)
            if event is None:
                event_id = f"{row.get('PRIMARY_SAMPLE_UNIT', 'psu')}_{row.get('STATION_NR', 'station')}_{event_time.strftime('%Y%m%d')}"
                event = FishEvent(
                    event_id=event_id,
                    time=event_time,
                    lat=lat,
                    lon=lon,
                    targets={col: 0.0 for col in target_columns},
                    metadata={"region": row.get("REGION_DESCRIPTION", "") or row.get("REGION", ""), "sub_region": row.get("SUB_REGION_NAME", "")},
                )
                by_key[key] = event

            target = species_to_target.get(row.get("SCIENTIFIC_NAME", "").strip())
            if target:
                event.targets[target] += num
    return list(by_key.values()), target_columns


def load_fwc_fim_events(path: Path, args: argparse.Namespace) -> tuple[list[FishEvent], list[str]]:
    species_pairs = FWC_FIM_DEFAULT_SPECIES
    if args.target_columns:
        species_pairs = [(name, sanitize_target_name(name)) for name in args.target_columns]
    elif args.top_n_species and args.top_n_species != len(FWC_FIM_DEFAULT_SPECIES):
        species_pairs = top_long_species_pairs(
            path,
            species_column="Scientificname",
            count_column="TotalNum",
            event_columns=["Reference"],
            top_n=args.top_n_species,
        )
    species_to_target = dict(species_pairs)
    target_columns = [target for _, target in species_pairs]
    by_ref: dict[str, FishEvent] = {}

    with path.open(newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                event_time = datetime.fromisoformat(row["Sampling_Date_UTC"]).replace(tzinfo=timezone.utc)
                lat = float(row["Latitude"])
                lon = float(row["Longitude"])
                total = parse_float(row.get("TotalNum", "0"))
            except (KeyError, ValueError):
                continue

            ref = row.get("Reference", "")
            event = by_ref.get(ref)
            if event is None:
                event = FishEvent(
                    event_id=ref,
                    time=event_time,
                    lat=lat,
                    lon=lon,
                    targets={col: 0.0 for col in target_columns},
                    metadata={"gear": row.get("Gear", "")},
                )
                by_ref[ref] = event

            target = species_to_target.get(row.get("Scientificname", "").strip())
            if target:
                event.targets[target] += total
    return list(by_ref.values()), target_columns


def load_tiles(tile_dirs: list[Path], progress_every: int = 100000) -> list[Tile]:
    tiles = []
    for tile_dir in tile_dirs:
        scanned = 0
        loaded_before = len(tiles)
        print(f"Scanning tiles under: {tile_dir}", flush=True)
        for path in tile_dir.rglob("*.npz"):
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                print(f"  scanned {scanned:,} files; loaded {len(tiles) - loaded_before:,} valid tile records", flush=True)
            try:
                with np.load(path, allow_pickle=False) as z:
                    date = scalar_to_str(z["date"])
                    lat = float(z["lat_center"])
                    lon = float(z["lon_center"])
            except Exception as exc:
                print(f"Skipping unreadable tile {path}: {exc}")
                continue
            if math.isfinite(lat) and math.isfinite(lon):
                tiles.append(Tile(path=path, date=parse_utc(date), lat=lat, lon=lon))
        print(f"  finished {tile_dir}: scanned {scanned:,}; loaded {len(tiles) - loaded_before:,}", flush=True)
    return tiles


def index_tiles_by_day(tiles: list[Tile]) -> dict[datetime, list[Tile]]:
    by_day: dict[datetime, list[Tile]] = defaultdict(list)
    for tile in tiles:
        day = datetime(tile.date.year, tile.date.month, tile.date.day, tzinfo=timezone.utc)
        by_day[day].append(tile)
    return by_day


def match_events_to_tiles(
    events: list[FishEvent],
    tiles_by_day: dict[datetime, list[Tile]],
    max_days: int,
    max_km: float,
    target_columns: list[str],
) -> list[dict[str, str]]:
    rows = []
    for event in events:
        event_day = datetime(event.time.year, event.time.month, event.time.day, tzinfo=timezone.utc)
        candidates = []
        for delta in range(-max_days, max_days + 1):
            candidates.extend(tiles_by_day.get(event_day + timedelta(days=delta), []))

        best_tile = None
        best_gap_days = math.inf
        best_km = math.inf
        for tile in candidates:
            km = haversine_km(event.lat, event.lon, tile.lat, tile.lon)
            if km > max_km:
                continue
            gap_days = abs((tile.date - event.time).total_seconds()) / 86400.0
            score = (gap_days, 1 if tile.date > event.time else 0, km)
            if best_tile is None or score < (best_gap_days, 1 if best_tile.date > event.time else 0, best_km):
                best_tile = tile
                best_gap_days = gap_days
                best_km = km

        if best_tile is None:
            continue

        row = {
            "tile_path": str(best_tile.path),
            "tile_date": best_tile.date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tile_lat": f"{best_tile.lat:.6f}",
            "tile_lon": f"{best_tile.lon:.6f}",
            "fish_event_id": event.event_id,
            "fish_time": event.time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fish_lat": f"{event.lat:.6f}",
            "fish_lon": f"{event.lon:.6f}",
            "match_day_gap": f"{best_gap_days:.4f}",
            "match_distance_km": f"{best_km:.4f}",
        }
        row.update(event.metadata)
        for col in target_columns:
            row[col] = f"{event.targets.get(col, 0.0):.6g}"
        rows.append(row)
    return rows


def write_manifest(rows: list[dict[str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(col for row in rows for col in row))
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_matched_tile_sst(rows: list[dict[str, str]]) -> None:
    fully_finite = 0
    all_nan = 0
    partial = 0
    read_error = 0
    for row in rows:
        try:
            with np.load(Path(row["tile_path"]), allow_pickle=False) as z:
                finite_fraction = float(np.isfinite(z["data"][-1]).mean())
        except Exception:
            read_error += 1
            continue
        if finite_fraction == 1.0:
            fully_finite += 1
        elif finite_fraction == 0.0:
            all_nan += 1
        else:
            partial += 1
    print(
        "Matched tile SST coverage: "
        f"fully_finite={fully_finite:,}, all_nan={all_nan:,}, partial={partial:,}, read_error={read_error:,}"
    )


def resolve_metadata_features(args: argparse.Namespace, rows: list[dict[str, str]]) -> list[str]:
    if not args.include_metadata:
        return []
    features = args.metadata_features or DEFAULT_METADATA_FEATURES
    if not rows:
        return features
    raw_columns = set(rows[0])
    missing_raw = [feature for feature in features if not is_derived_metadata_feature(feature) and feature not in raw_columns]
    if missing_raw:
        print(f"Metadata features missing from manifest and filled as 0: {', '.join(missing_raw)}", flush=True)
    return features


def is_derived_metadata_feature(feature: str) -> bool:
    return (
        feature in {
            "fish_month_sin",
            "fish_month_cos",
            "tile_month_sin",
            "tile_month_cos",
            "fish_dayofyear_sin",
            "fish_dayofyear_cos",
            "tile_dayofyear_sin",
            "tile_dayofyear_cos",
        }
        or parse_coordinate_basis_feature(feature) is not None
    )


def metadata_vector(
    row: dict[str, str],
    metadata_features: list[str],
    metadata_mean: np.ndarray | None = None,
    metadata_std: np.ndarray | None = None,
) -> np.ndarray:
    values = np.array([metadata_feature_value(row, feature) for feature in metadata_features], dtype=np.float32)
    if metadata_mean is not None and metadata_std is not None:
        values = (values - metadata_mean) / metadata_std
    return values


def compute_metadata_normalization(
    rows: list[dict[str, str]],
    train_indices: list[int],
    metadata_features: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.stack([metadata_vector(rows[int(idx)], metadata_features) for idx in train_indices]).astype(np.float32)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean.astype(np.float32), std


def print_metadata_normalization(metadata_features: list[str], mean: np.ndarray, std: np.ndarray) -> None:
    print("Metadata standardization: using train split mean/std.", flush=True)
    for feature, mu, sigma in zip(metadata_features, mean, std):
        print(f"Metadata standardization: {feature} mean={mu:.6g} std={sigma:.6g}", flush=True)


def metadata_feature_value(row: dict[str, str], feature: str) -> float:
    if feature == "fish_month_sin":
        return month_circular_feature(row.get("fish_time", ""), "sin")
    if feature == "fish_month_cos":
        return month_circular_feature(row.get("fish_time", ""), "cos")
    if feature == "tile_month_sin":
        return month_circular_feature(row.get("tile_date", ""), "sin")
    if feature == "tile_month_cos":
        return month_circular_feature(row.get("tile_date", ""), "cos")
    if feature == "fish_dayofyear_sin":
        return dayofyear_circular_feature(row.get("fish_time", ""), "sin")
    if feature == "fish_dayofyear_cos":
        return dayofyear_circular_feature(row.get("fish_time", ""), "cos")
    if feature == "tile_dayofyear_sin":
        return dayofyear_circular_feature(row.get("tile_date", ""), "sin")
    if feature == "tile_dayofyear_cos":
        return dayofyear_circular_feature(row.get("tile_date", ""), "cos")
    coordinate_basis = parse_coordinate_basis_feature(feature)
    if coordinate_basis is not None:
        source, axis, component, frequency = coordinate_basis
        row_key = f"{source}_{axis}"
        value = parse_float(row.get(row_key, "0"))
        return coordinate_circular_feature(value, axis, component, frequency)
    return parse_float(row.get(feature, "0"))


def month_circular_feature(text: str, component: str) -> float:
    try:
        month = parse_utc(text).month
    except Exception:
        return 0.0
    angle = 2.0 * math.pi * (month - 1) / 12.0
    return math.sin(angle) if component == "sin" else math.cos(angle)


def dayofyear_circular_feature(text: str, component: str) -> float:
    try:
        day_of_year = parse_utc(text).timetuple().tm_yday
    except Exception:
        return 0.0
    angle = 2.0 * math.pi * (day_of_year - 1) / 365.25
    return math.sin(angle) if component == "sin" else math.cos(angle)


def parse_coordinate_basis_feature(feature: str) -> tuple[str, str, str, int] | None:
    parts = feature.split("_")
    if len(parts) != 4:
        return None
    source, axis, component, frequency_text = parts
    if source not in {"fish", "tile"} or axis not in {"lat", "lon"} or component not in {"sin", "cos"}:
        return None
    if not frequency_text.startswith("f"):
        return None
    try:
        frequency = int(frequency_text[1:])
    except ValueError:
        return None
    if frequency < 1:
        return None
    return source, axis, component, frequency


def coordinate_circular_feature(value: float, axis: str, component: str, frequency: int) -> float:
    if not math.isfinite(value):
        return 0.0
    if axis == "lat":
        scaled = (max(-90.0, min(90.0, value)) + 90.0) / 180.0
    else:
        scaled = ((value + 180.0) % 360.0) / 360.0
    angle = 2.0 * math.pi * frequency * scaled
    return math.sin(angle) if component == "sin" else math.cos(angle)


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
        preds = model(pixel_values, metadata)
        loss = loss_fn(preds, targets)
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
    pred_batches = []
    target_batches = []
    for batch in loader:
        pixel_values, metadata, targets = unpack_batch(batch)
        pixel_values = pixel_values.to(device, non_blocking=True)
        metadata = metadata.to(device, non_blocking=True) if metadata is not None else None
        targets = targets.to(device, non_blocking=True)
        preds = model(pixel_values, metadata)
        loss = loss_fn(preds, targets)
        total_loss += float(loss) * pixel_values.size(0)
        total_n += pixel_values.size(0)
        pred_batches.append(preds.detach().cpu().numpy())
        target_batches.append(targets.detach().cpu().numpy())
    preds_np = np.concatenate(pred_batches, axis=0) if pred_batches else np.empty((0, 0), dtype=np.float32)
    targets_np = np.concatenate(target_batches, axis=0) if target_batches else np.empty((0, 0), dtype=np.float32)
    return total_loss / max(total_n, 1), preds_np, targets_np


def unpack_batch(batch):
    if len(batch) == 3:
        pixel_values, metadata, targets = batch
        return pixel_values, metadata, targets
    pixel_values, targets = batch
    return pixel_values, None, targets


def regression_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
    target_columns: list[str],
    epoch: int,
    split: str,
    target_transform: str,
) -> list[dict[str, object]]:
    rows = []
    for space, y_true, y_pred in metric_spaces(targets, preds, target_transform):
        for idx, target in enumerate(target_columns):
            true_col = y_true[:, idx]
            pred_col = y_pred[:, idx]
            residual = pred_col - true_col
            rmse = float(np.sqrt(np.mean(residual ** 2)))
            mae = float(np.mean(np.abs(residual)))
            ss_res = float(np.sum(residual ** 2))
            ss_tot = float(np.sum((true_col - np.mean(true_col)) ** 2))
            r2 = math.nan if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
            rows.append(
                {
                    "epoch": epoch,
                    "split": split,
                    "space": space,
                    "target": target,
                    "n": int(len(true_col)),
                    "r2": r2,
                    "rmse": rmse,
                    "mae": mae,
                    "mean_observed": float(np.mean(true_col)),
                    "mean_predicted": float(np.mean(pred_col)),
                }
            )
    return rows


def metric_spaces(
    targets: np.ndarray,
    preds: np.ndarray,
    target_transform: str,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    spaces = [("transformed", targets, preds)]
    if target_transform == "log1p":
        spaces.append(("raw", np.expm1(targets), np.maximum(0.0, np.expm1(preds))))
    return spaces


def mean_metric(metrics: list[dict[str, object]], metric: str, space: str) -> float:
    values = [float(row[metric]) for row in metrics if row["space"] == space and math.isfinite(float(row[metric]))]
    return float(np.mean(values)) if values else math.nan


def format_metric(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.4f}"


def print_metrics_table(metrics: list[dict[str, object]], title: str) -> None:
    print(title, flush=True)
    print("target,space,n,r2,rmse,mae,mean_observed,mean_predicted", flush=True)
    for row in metrics:
        print(
            f"{row['target']},{row['space']},{row['n']},"
            f"{format_metric(float(row['r2']))},"
            f"{format_metric(float(row['rmse']))},"
            f"{format_metric(float(row['mae']))},"
            f"{format_metric(float(row['mean_observed']))},"
            f"{format_metric(float(row['mean_predicted']))}",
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
    preds: np.ndarray,
    target_transform: str,
) -> None:
    indices = list(getattr(val_ds, "indices", range(len(targets))))
    fieldnames = [
        "row_index",
        "fish_event_id",
        "tile_path",
        "tile_date",
        "fish_time",
        "target",
        "observed_transformed",
        "predicted_transformed",
        "residual_transformed",
    ]
    include_raw = target_transform == "log1p"
    if include_raw:
        fieldnames.extend(["observed_raw", "predicted_raw", "residual_raw"])

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for out_i, row_index in enumerate(indices):
            source = source_rows[int(row_index)]
            for target_i, target in enumerate(target_columns):
                observed = float(targets[out_i, target_i])
                predicted = float(preds[out_i, target_i])
                row = {
                    "row_index": int(row_index),
                    "fish_event_id": source.get("fish_event_id", ""),
                    "tile_path": source.get("tile_path", ""),
                    "tile_date": source.get("tile_date", ""),
                    "fish_time": source.get("fish_time", ""),
                    "target": target,
                    "observed_transformed": observed,
                    "predicted_transformed": predicted,
                    "residual_transformed": predicted - observed,
                }
                if include_raw:
                    observed_raw = float(np.expm1(observed))
                    predicted_raw = float(max(0.0, np.expm1(predicted)))
                    row.update(
                        {
                            "observed_raw": observed_raw,
                            "predicted_raw": predicted_raw,
                            "residual_raw": predicted_raw - observed_raw,
                        }
                    )
                writer.writerow(row)


def call_backbone_encoder(backbone: nn.Module, pixel_values: torch.Tensor):
    pixel_values = pixel_values.unsqueeze(2)
    try:
        return backbone(pixel_values)
    except TypeError:
        try:
            return backbone(x=pixel_values)
        except TypeError:
            return backbone(pixel_values=pixel_values)


def pool_encoder_outputs(outputs) -> torch.Tensor:
    if isinstance(outputs, dict):
        for key in ("last_hidden_state", "features", "x", "out"):
            if key in outputs:
                outputs = outputs[key]
                break
        else:
            outputs = next(value for value in outputs.values() if isinstance(value, torch.Tensor))

    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return outputs.pooler_output
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        x = outputs.last_hidden_state
    elif isinstance(outputs, (tuple, list)):
        x = outputs[-1]
    else:
        x = outputs

    if x.ndim == 5:
        return x.mean(dim=(2, 3, 4))
    if x.ndim == 4:
        return x.mean(dim=(2, 3))
    if x.ndim == 3:
        return x.mean(dim=1)
    if x.ndim == 2:
        return x
    raise RuntimeError(f"Do not know how to pool backbone output with shape {tuple(x.shape)}")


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
            "target_transform": args.target_transform,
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


def scalar_to_str(value: np.ndarray) -> str:
    raw = value.item()
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)


def parse_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_float(text: str | None) -> float:
    try:
        value = float(text or 0.0)
    except ValueError:
        return 0.0
    return value if math.isfinite(value) else 0.0


def is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


def sanitize_target_name(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--fish-csv", type=Path, help="Raw fish CSV or manifest CSV. Overrides --manifest-csv when provided.")
    parser.add_argument("--dataset-type", choices=["auto", "manifest", "gf_maxn", "fwc_fim", "crcp_long"], default="auto")
    parser.add_argument("--tiles-dir", type=Path, action="append", help="Tile root to search. May be repeated; defaults to tiles, tiles 2, tiles 3, and tiles 4 when present.")
    parser.add_argument("--matched-manifest-csv", type=Path, help="Optional path to save the matched fish/tile table used for training.")
    parser.add_argument("--prepare-only", action="store_true", help="Build/load training rows, optionally write --matched-manifest-csv, then exit before model training.")
    parser.add_argument("--target-columns", nargs="+", help="Target columns for manifests/GF, or scientific names for CRCP long CSVs.")
    parser.add_argument("--target-columns-file", type=Path, help="Newline-delimited target columns, useful for combined manifests.")
    parser.add_argument("--top-n-species", type=int, default=10, help="GF MAXN species targets to choose by event prevalence when --target-columns is omitted.")
    parser.add_argument("--target-transform", choices=["log1p", "none"], default="log1p")
    parser.add_argument("--nan-fill-value", type=float, default=0.0, help="Value used for NaN/inf tile pixels before passing tensors to Granite; default 0.0 is normalized mean.")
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
    parser.add_argument("--tile-progress-every", type=int, default=100000, help="Print progress every N tile files while building raw fish/tile matches; 0 disables progress.")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "model_runs" / "granite_top3_head")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--local-files-only", action="store_true", help="Load the Hugging Face model from local cache/path only; do not try network access.")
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
