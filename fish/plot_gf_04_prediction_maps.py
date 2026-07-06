#!/usr/bin/env python3
"""Generate seasonal fish prediction maps from a metadata-only CatBoost model."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO / "fish" / "model_runs" / "catboost_granite_gf_housekeeping_grid" / "04_metadata_only_catboost_no_ecology"
DEFAULT_BUNDLE = (
    REPO
    / "fish"
    / "model_runs"
    / "prediction_map_artifact_exports"
    / "gf_04_metadata_only_catboost_no_ecology_prediction_map_artifacts.zip"
)
DEFAULT_MANIFEST = REPO / "fish" / "gf_maxn_top10_granite_manifest.csv"
DEFAULT_OUT_DIR = REPO / "fish" / "visuals" / "prediction_maps" / "gf_04_metadata_only_catboost_no_ecology"
DEFAULT_SHORELINE = REPO / "Florida_Shoreline_1to12000_Scale_Polygon.geojson"
DEFAULT_CRM = REPO / "crm_vol3_2023.nc"
SEASONS = [
    ("Winter", "2020-01-15T12:00:00Z"),
    ("Spring", "2020-04-15T12:00:00Z"),
    ("Summer", "2020-07-15T12:00:00Z"),
    ("Fall", "2020-10-15T12:00:00Z"),
]


def main() -> None:
    args = parse_args()
    set_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with artifact_context(args) as run_dir:
        config = read_json(run_dir / "config.json")
        targets = resolve_targets(args, config, run_dir)
        cb = import_catboost()
        manifest = pd.read_csv(args.manifest_csv)
        grid_cache: dict[str, tuple[pd.DataFrame, np.ndarray, pd.DataFrame]] = {}

        for target in targets:
            model_path = run_dir / target / f"{target}_bin_classifier.cbm"
            if not model_path.exists():
                print(f"Skipping {target}; missing model {model_path}")
                continue
            source_dataset = source_dataset_for_target(target, config)
            if source_dataset not in grid_cache:
                grid = build_prediction_grid(args, config, manifest, source_dataset)
                feature_matrix = build_feature_matrix(grid, config)
                metadata = write_grid_metadata(args.out_dir / f"{source_dataset}_prediction_grid_metadata.csv", grid)
                grid_cache[source_dataset] = (grid, feature_matrix, metadata)
            _grid, feature_matrix, metadata = grid_cache[source_dataset]
            model = cb.CatBoostClassifier()
            model.load_model(model_path)
            probs = expand_probs(model.classes_, model.predict_proba(feature_matrix))
            pred = metadata.copy()
            pred["target"] = target
            pred["prob_presence"] = 1.0 - probs[:, 0]
            pred["prob_hotspot"] = probs[:, 2]
            pred["prob_hotspot_given_present"] = probs[:, 2] / np.clip(pred["prob_presence"], 1e-8, None)
            pred["source_dataset"] = source_dataset
            pred_path = args.out_dir / f"{safe_stem(target)}_seasonal_grid_predictions.csv"
            pred.to_csv(pred_path, index=False)
            plot_target_maps(pred, target, args.out_dir / f"{safe_stem(target)}_seasonal_presence_hotspot_maps")

    print(f"Wrote maps and prediction grids to: {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--artifact-zip", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shoreline-geojson", type=Path, default=DEFAULT_SHORELINE)
    parser.add_argument("--crm-nc", type=Path, default=DEFAULT_CRM)
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--grid-step", type=float, default=0.05, help="Lat/lon grid spacing in decimal degrees.")
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"))
    parser.add_argument("--padding-deg", type=float, default=0.15)
    parser.add_argument("--max-shore-km", type=float, default=250.0)
    parser.add_argument("--min-depth-m", type=float, default=1.0)
    parser.add_argument("--candidate-shore-segments", type=int, default=4096)
    return parser.parse_args()


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 450,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


class artifact_context:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.tmp: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        if (self.args.run_dir / "config.json").exists():
            return self.args.run_dir
        if not self.args.artifact_zip.exists():
            raise SystemExit(
                "Missing prediction map artifacts. Expected either:\n"
                f"  {self.args.run_dir / 'config.json'}\n"
                f"  {self.args.artifact_zip}\n"
                "Run fish/run_export_gf_04_prediction_map_artifacts.sbatch on HPC and pull back the zip."
            )
        self.tmp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(self.args.artifact_zip) as zf:
            zf.extractall(self.tmp.name)
        run_dir = Path(self.tmp.name) / "run"
        if not (run_dir / "config.json").exists():
            raise SystemExit(f"Artifact zip did not contain run/config.json: {self.args.artifact_zip}")
        return run_dir

    def __exit__(self, *_exc: object) -> None:
        if self.tmp is not None:
            self.tmp.cleanup()


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def resolve_targets(args: argparse.Namespace, config: dict[str, Any], run_dir: Path) -> list[str]:
    if args.targets:
        return args.targets
    targets = []
    for target in config.get("target_columns", []):
        model_path = run_dir / target / f"{target}_bin_classifier.cbm"
        if model_path.exists():
            targets.append(target)
    return targets


def import_catboost():
    try:
        import catboost

        return catboost
    except ImportError as exc:
        raise SystemExit("catboost is required locally to generate prediction maps.") from exc


def build_prediction_grid(args: argparse.Namespace, config: dict[str, Any], manifest: pd.DataFrame, source_dataset: str) -> pd.DataFrame:
    lon_min, lon_max, lat_min, lat_max = resolve_bbox(args, manifest, source_dataset)
    lons = np.arange(lon_min, lon_max + args.grid_step / 2, args.grid_step)
    lats = np.arange(lat_min, lat_max + args.grid_step / 2, args.grid_step)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    base = pd.DataFrame({"fish_lon": lon_grid.ravel(), "fish_lat": lat_grid.ravel()})

    distance_sampler = ShoreDistanceSampler(args.shoreline_geojson, float(base["fish_lat"].mean()), float(base["fish_lon"].mean()), args.candidate_shore_segments)
    depth_sampler = CrmSampler(args.crm_nc)
    base["distance_to_shore_km"] = distance_sampler.sample_many(base["fish_lat"].to_numpy(), base["fish_lon"].to_numpy())
    base["ocean_depth_m"] = [depth_sampler.sample(lat, lon) for lat, lon in zip(base["fish_lat"], base["fish_lon"])]
    base = base[(base["ocean_depth_m"] >= args.min_depth_m) & (base["distance_to_shore_km"] <= args.max_shore_km)].copy()
    base["log10_distance_to_shore_km"] = np.log10(np.clip(base["distance_to_shore_km"], 1e-6, None))
    base["log10_ocean_depth_m"] = np.log10(np.clip(base["ocean_depth_m"], 1e-6, None))
    base["tile_lat"] = base["fish_lat"]
    base["tile_lon"] = base["fish_lon"]
    base["match_day_gap"] = 0.0
    base["match_distance_km"] = 0.0

    rows = []
    for season, timestamp in SEASONS:
        season_df = base.copy()
        season_df["season"] = season
        season_df["fish_time"] = timestamp
        season_df["tile_date"] = timestamp
        season_df["fish_year"] = 2020
        season_df["fish_month"] = pd.to_datetime(timestamp).month
        season_df["source_dataset"] = source_dataset
        season_df["gear"] = default_category(config, "gear")
        season_df["region"] = default_category(config, "region")
        season_df["sub_region"] = default_category(config, "sub_region")
        rows.append(season_df)
    return pd.concat(rows, ignore_index=True)


def resolve_bbox(args: argparse.Namespace, manifest: pd.DataFrame, source_dataset: str) -> tuple[float, float, float, float]:
    if args.bbox:
        return tuple(args.bbox)  # type: ignore[return-value]
    if "source_dataset" in manifest.columns and source_dataset:
        subset = manifest[manifest["source_dataset"].astype(str) == source_dataset]
        if not subset.empty:
            manifest = subset
    lon_min = float(manifest["fish_lon"].min()) - args.padding_deg
    lon_max = float(manifest["fish_lon"].max()) + args.padding_deg
    lat_min = float(manifest["fish_lat"].min()) - args.padding_deg
    lat_max = float(manifest["fish_lat"].max()) + args.padding_deg
    return lon_min, lon_max, lat_min, lat_max


def source_dataset_for_target(target: str, config: dict[str, Any]) -> str:
    if "__" in target:
        return target.split("__", 1)[0]
    return default_category(config, "source_dataset")


def default_category(config: dict[str, Any], feature: str) -> str:
    cats = (config.get("metadata_categorical_categories") or {}).get(feature) or []
    if cats:
        return str(cats[0])
    if feature == "source_dataset":
        return "gf"
    return "NA"


class ShoreDistanceSampler:
    def __init__(self, path: Path, lat0: float, lon0: float, candidate_segments: int) -> None:
        starts, ends = read_shoreline_segments(path, lat0, lon0)
        self.starts = starts
        self.ends = ends
        self.lat0 = lat0
        self.lon0 = lon0
        self.k = min(candidate_segments, len(starts))
        self.tree = cKDTree((starts + ends) / 2.0)

    def sample_many(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        out = np.empty(len(lats), dtype=np.float64)
        for idx, (lat, lon) in enumerate(zip(lats, lons)):
            point = np.asarray(project(float(lon), float(lat), self.lat0, self.lon0), dtype=np.float64)
            _, indices = self.tree.query(point, k=self.k)
            indices = np.atleast_1d(indices)
            out[idx] = min_distance_to_segments(point, self.starts[indices], self.ends[indices])
        return out


def read_shoreline_segments(path: Path, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as f:
        data = json.load(f)
    starts = []
    ends = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        polygons = [coords] if geometry.get("type") == "Polygon" else coords if geometry.get("type") == "MultiPolygon" else []
        for polygon in polygons:
            for ring in polygon:
                points = [project(lon, lat, lat0, lon0) for lon, lat, *_ in ring]
                for a, b in zip(points[:-1], points[1:]):
                    if a != b:
                        starts.append(a)
                        ends.append(b)
    if not starts:
        raise SystemExit(f"No shoreline segments found in {path}")
    return np.asarray(starts), np.asarray(ends)


def project(lon: float, lat: float, lat0: float, lon0: float) -> tuple[float, float]:
    x = (lon - lon0) * 111.320 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 110.574
    return x, y


def min_distance_to_segments(point: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> float:
    vectors = ends - starts
    lengths2 = np.sum(vectors * vectors, axis=1)
    offsets = point - starts
    t = np.divide(np.sum(offsets * vectors, axis=1), lengths2, out=np.zeros_like(lengths2), where=lengths2 > 0)
    t = np.clip(t, 0.0, 1.0)
    closest = starts + vectors * t[:, None]
    return float(np.sqrt(np.sum((closest - point) ** 2, axis=1)).min())


class CrmSampler:
    def __init__(self, path: Path) -> None:
        self.handle = h5py.File(path, "r")
        self.lat = self.handle["lat"][:]
        self.lon = self.handle["lon"][:]
        self.z = self.handle["z"]
        fill = self.z.attrs.get("_FillValue", -99999.0)
        self.fill_value = float(np.asarray(fill).ravel()[0])
        self.lat_ascending = bool(self.lat[-1] > self.lat[0])
        self.lon_ascending = bool(self.lon[-1] > self.lon[0])

    def sample(self, lat: float, lon: float) -> float:
        if lat < self.lat.min() or lat > self.lat.max() or lon < self.lon.min() or lon > self.lon.max():
            return float("nan")
        i = nearest_index(self.lat, lat, self.lat_ascending)
        j = nearest_index(self.lon, lon, self.lon_ascending)
        elevation = float(self.z[i, j])
        if not math.isfinite(elevation) or elevation == self.fill_value:
            return float("nan")
        return max(0.0, -elevation)


def nearest_index(values: np.ndarray, value: float, ascending: bool) -> int:
    if ascending:
        idx = int(np.searchsorted(values, value))
    else:
        idx = len(values) - int(np.searchsorted(values[::-1], value))
    candidates = [max(0, min(len(values) - 1, idx))]
    candidates += [max(0, candidates[0] - 1), min(len(values) - 1, candidates[0] + 1)]
    return min(set(candidates), key=lambda k: abs(float(values[k]) - value))


def build_feature_matrix(grid: pd.DataFrame, config: dict[str, Any]) -> np.ndarray:
    blocks = []
    numeric_features = config.get("metadata_numeric_features", [])
    if numeric_features:
        matrix = np.stack([metadata_numeric_vector(row, numeric_features) for row in grid.to_dict("records")]).astype(np.float32)
        mean = np.asarray(config.get("metadata_numeric_mean", []), dtype=np.float32)
        std = np.asarray(config.get("metadata_numeric_std", []), dtype=np.float32)
        matrix = (matrix - mean) / std
        blocks.append(matrix)
    for feature in config.get("metadata_categorical_features", []):
        categories = config.get("metadata_categorical_categories", {}).get(feature, [])
        one_hot = np.zeros((len(grid), len(categories)), dtype=np.float32)
        category_to_idx = {value: idx for idx, value in enumerate(categories)}
        for row_idx, value in enumerate(grid.get(feature, "NA")):
            if value in category_to_idx:
                one_hot[row_idx, category_to_idx[value]] = 1.0
        blocks.append(one_hot)
    if not blocks:
        raise SystemExit("Model config does not contain metadata features.")
    return np.concatenate(blocks, axis=1).astype(np.float32)


def metadata_numeric_vector(row: dict[str, Any], features: list[str]) -> np.ndarray:
    return np.array([metadata_numeric_value(row, feature) for feature in features], dtype=np.float32)


def metadata_numeric_value(row: dict[str, Any], feature: str) -> float:
    if feature == "fish_year":
        return float(pd.to_datetime(row.get("fish_time")).year)
    if feature == "fish_month":
        return float(pd.to_datetime(row.get("fish_time")).month)
    if feature == "fish_dayofyear_sin":
        day = pd.to_datetime(row.get("fish_time")).dayofyear
        return math.sin(2.0 * math.pi * (day - 1) / 365.25)
    if feature == "fish_dayofyear_cos":
        day = pd.to_datetime(row.get("fish_time")).dayofyear
        return math.cos(2.0 * math.pi * (day - 1) / 365.25)
    if feature == "fish_month_sin":
        month = pd.to_datetime(row.get("fish_time")).month
        return math.sin(2.0 * math.pi * (month - 1) / 12.0)
    if feature == "fish_month_cos":
        month = pd.to_datetime(row.get("fish_time")).month
        return math.cos(2.0 * math.pi * (month - 1) / 12.0)
    if feature == "tile_month_sin":
        month = pd.to_datetime(row.get("tile_date")).month
        return math.sin(2.0 * math.pi * (month - 1) / 12.0)
    if feature == "tile_month_cos":
        month = pd.to_datetime(row.get("tile_date")).month
        return math.cos(2.0 * math.pi * (month - 1) / 12.0)
    try:
        value = float(row.get(feature, 0.0))
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) else 0.0


def expand_probs(classes: np.ndarray, probs: np.ndarray) -> np.ndarray:
    expanded = np.zeros((probs.shape[0], 3), dtype=np.float32)
    for col_idx, cls in enumerate(classes):
        expanded[:, int(cls)] = probs[:, col_idx]
    return expanded


def write_grid_metadata(path: Path, grid: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "season",
        "fish_lat",
        "fish_lon",
        "fish_time",
        "distance_to_shore_km",
        "ocean_depth_m",
        "log10_distance_to_shore_km",
        "log10_ocean_depth_m",
    ]
    metadata = grid[keep].copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(path, index=False)
    return metadata


def plot_target_maps(pred: pd.DataFrame, target: str, stem: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.2), sharex=True, sharey=True, constrained_layout=True)
    metric_rows = [("prob_presence", "Presence probability"), ("prob_hotspot", "Hotspot probability")]
    for row_idx, (metric, row_label) in enumerate(metric_rows):
        values = pred[metric].to_numpy()
        vmax = float(np.nanpercentile(values, 98)) if np.isfinite(values).any() else 1.0
        vmax = max(vmax, 0.05)
        for col_idx, (season, _timestamp) in enumerate(SEASONS):
            ax = axes[row_idx, col_idx]
            season_df = pred[pred["season"] == season]
            sc = ax.scatter(
                season_df["fish_lon"],
                season_df["fish_lat"],
                c=season_df[metric],
                s=8,
                marker="s",
                cmap="viridis",
                vmin=0,
                vmax=vmax,
                linewidths=0,
            )
            if row_idx == 0:
                ax.set_title(season)
            if col_idx == 0:
                ax.set_ylabel(row_label)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, color="#d8d8d8", lw=0.35, alpha=0.6)
        cbar = fig.colorbar(sc, ax=axes[row_idx, :], fraction=0.025, pad=0.01)
        cbar.set_label(row_label)
    fig.suptitle(format_species_label(target), y=1.02, fontsize=12)
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(stem.with_suffix(ext), bbox_inches="tight")
    plt.close(fig)


def format_species_label(name: str) -> str:
    if "__" in name:
        dataset, species = name.split("__", 1)
        return f"{dataset}: {species.replace('_', ' ')}"
    return name.replace("_", " ")


def safe_stem(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


if __name__ == "__main__":
    main()
