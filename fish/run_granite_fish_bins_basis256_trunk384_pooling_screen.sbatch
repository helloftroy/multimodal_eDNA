#!/bin/bash
#SBATCH --job-name=granite_basis_pool
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_fish_bins_basis256_trunk384_pooling_screen_%j.out
#SBATCH --error=granite_fish_bins_basis256_trunk384_pooling_screen_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
POOLING_CONFIGS="${POOLING_CONFIGS:-mean|mean|16;spatial16|spatial_tokens|16;attention|attention|16}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_${DATASET}_bins_basis256_trunk384_pooling_screen}"

export FEATURE_MODE="${FEATURE_MODE:-all}"
export MODEL_STRUCTURE="${MODEL_STRUCTURE:-hierarchical}"
export HIERARCHICAL_TRAINING_MODE="${HIERARCHICAL_TRAINING_MODE:-presence_then_hotspot}"
export HIERARCHICAL_HEAD_MODE="${HIERARCHICAL_HEAD_MODE:-shared}"
export SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-384}"
export METADATA_HIDDEN_DIM="${METADATA_HIDDEN_DIM:-256}"
export METADATA_EMBEDDING_DIM="${METADATA_EMBEDDING_DIM:-256}"
export WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_GROUP="${WANDB_GROUP:-basis256_trunk384_pooling_screen_${DATASET}}"
export WANDB_TAGS="${WANDB_TAGS:-basis256 trunk384 shared-trunk pooling-screen feature-all}"
export METADATA_FEATURES="${METADATA_FEATURES:-fish_lat fish_lon tile_lat tile_lon match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos tile_dayofyear_sin tile_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 tile_lat_sin_f1 tile_lat_cos_f1 tile_lat_sin_f2 tile_lat_cos_f2 tile_lat_sin_f4 tile_lat_cos_f4 tile_lon_sin_f1 tile_lon_cos_f1 tile_lon_sin_f2 tile_lon_cos_f2 tile_lon_sin_f4 tile_lon_cos_f4}"

echo "Dataset: ${DATASET}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Pooling configs: ${POOLING_CONFIGS}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Model structure: ${MODEL_STRUCTURE}"
echo "Hierarchical training mode: ${HIERARCHICAL_TRAINING_MODE}"
echo "Hierarchical head mode: ${HIERARCHICAL_HEAD_MODE}"
echo "Shared head hidden dim: ${SHARED_HEAD_HIDDEN_DIM}"
echo "Metadata hidden dim: ${METADATA_HIDDEN_DIM}"
echo "Metadata embedding dim: ${METADATA_EMBEDDING_DIM}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"

SUMMARY_FILE="$(mktemp)"
echo "run_name,pooling_mode,num_spatial_tokens,val_presence_auroc,val_presence_auprc,val_hotspot_auprc_present_only,val_bin_accuracy,test_presence_auroc,test_presence_auprc,test_hotspot_auprc_present_only,test_bin_accuracy" > "${SUMMARY_FILE}"

IFS=';' read -r -a CONFIGS <<< "${POOLING_CONFIGS}"
for CONFIG in "${CONFIGS[@]}"; do
  IFS='|' read -r RUN_NAME POOLING_MODE NUM_SPATIAL_TOKENS <<< "${CONFIG}"
  if [ -z "${RUN_NAME}" ] || [ -z "${POOLING_MODE}" ] || [ -z "${NUM_SPATIAL_TOKENS}" ]; then
    echo "Bad POOLING_CONFIGS entry: ${CONFIG}" >&2
    exit 2
  fi

  export OUT_DIR="${BASE_OUT_DIR}/${RUN_NAME}"
  export WANDB_RUN_NAME="${RUN_NAME}"
  export POOLING_MODE
  export NUM_SPATIAL_TOKENS

  RUN_LOG="$(mktemp)"
  echo ""
  echo "######## BASIS_POOLING_BEGIN ${RUN_NAME} ########"
  echo "pooling_mode=${POOLING_MODE} num_spatial_tokens=${NUM_SPATIAL_TOKENS} out_dir=${OUT_DIR}"

  bash run_granite_fish_bins.sbatch "${DATASET}" 2>&1 | tee "${RUN_LOG}"

  "${PYTHON_BIN}" -c '
import math
import sys

run_name, pooling_mode, num_spatial_tokens, path = sys.argv[1:5]
metrics = []
with open(path, errors="replace") as f:
    for line in f:
        if not line.startswith("FINAL_BIN_METRIC"):
            continue
        row = {}
        for part in line.strip().split("\t")[1:]:
            if "=" in part:
                key, value = part.split("=", 1)
                row[key] = value
        metrics.append(row)

def mean(split, key):
    vals = []
    for row in metrics:
        if row.get("split") != split:
            continue
        try:
            value = float(row.get(key, "nan"))
        except ValueError:
            continue
        if math.isfinite(value):
            vals.append(value)
    return sum(vals) / len(vals) if vals else math.nan

keys = [
    ("val", "presence_auroc"),
    ("val", "presence_auprc"),
    ("val", "hotspot_auprc_present_only"),
    ("val", "bin_accuracy"),
    ("test", "presence_auroc"),
    ("test", "presence_auprc"),
    ("test", "hotspot_auprc_present_only"),
    ("test", "bin_accuracy"),
]
values = [run_name, pooling_mode, num_spatial_tokens]
values.extend("nan" if math.isnan(mean(split, key)) else f"{mean(split, key):.4f}" for split, key in keys)
print(",".join(values))
' "${RUN_NAME}" "${POOLING_MODE}" "${NUM_SPATIAL_TOKENS}" "${RUN_LOG}" >> "${SUMMARY_FILE}"

  echo "######## BASIS_POOLING_END ${RUN_NAME} ########"
done

echo ""
echo "=== Granite Fish Bin Basis256 Trunk384 Pooling Summary ==="
cat "${SUMMARY_FILE}"

echo "Job finished: $(date)"
