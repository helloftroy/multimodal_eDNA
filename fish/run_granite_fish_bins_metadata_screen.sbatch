#!/bin/bash
#SBATCH --job-name=granite_meta_bins
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=granite_fish_bins_metadata_screen_%j.out
#SBATCH --error=granite_fish_bins_metadata_screen_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FEATURE_MODE="${FEATURE_MODE:-metadata}"
MODEL_STRUCTURE="${MODEL_STRUCTURE:-hierarchical}"
ORDINAL_LOSS="${ORDINAL_LOSS:-ce}"
HIERARCHICAL_TRAINING_MODE="${HIERARCHICAL_TRAINING_MODE:-joint}"
PRESENCE_EPOCHS="${PRESENCE_EPOCHS:-0}"
HOTSPOT_EPOCHS="${HOTSPOT_EPOCHS:-0}"
HOTSPOT_QUANTILE="${HOTSPOT_QUANTILE:-0.75}"
HOTSPOT_LOSS_WEIGHT="${HOTSPOT_LOSS_WEIGHT:-1.0}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
HEAD_ARCHITECTURE="${HEAD_ARCHITECTURE:-original}"
DROPOUT="${DROPOUT:-0.2}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.0}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-0}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
WANDB="${WANDB:-1}"
WANDB_ENTITY="${WANDB_ENTITY:-parkmhelen-national-oceanic-and-atmospheric-administration}"
WANDB_PROJECT="${WANDB_PROJECT:-granite-fish-bins}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_GROUP="${WANDB_GROUP:-metadata_screen_${DATASET}_${MODEL_STRUCTURE}}"
WANDB_TAGS="${WANDB_TAGS:-metadata-screen}"
METADATA_SCREEN_CONFIGS="${METADATA_SCREEN_CONFIGS:-base64|64|64|base;base128|128|128|base;base256|256|256|base;doy128|128|128|doy;basis128|128|128|basis;basis256|256|256|basis}"

BASE_METADATA_FEATURES="${BASE_METADATA_FEATURES:-fish_lat fish_lon tile_lat tile_lon match_day_gap match_distance_km fish_month_sin fish_month_cos tile_month_sin tile_month_cos}"
DOY_METADATA_FEATURES="${DOY_METADATA_FEATURES:-fish_lat fish_lon tile_lat tile_lon match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos tile_dayofyear_sin tile_dayofyear_cos}"
BASIS_METADATA_FEATURES="${BASIS_METADATA_FEATURES:-fish_lat fish_lon tile_lat tile_lon match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos tile_dayofyear_sin tile_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 tile_lat_sin_f1 tile_lat_cos_f1 tile_lat_sin_f2 tile_lat_cos_f2 tile_lat_sin_f4 tile_lat_cos_f4 tile_lon_sin_f1 tile_lon_cos_f1 tile_lon_sin_f2 tile_lon_cos_f2 tile_lon_sin_f4 tile_lon_cos_f4 distance_to_shore_km log10_distance_to_shore_km ocean_depth_m log10_ocean_depth_m}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_bins_metadata_screen}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_bins_metadata_screen}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_bins_metadata_screen}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

if [ "${FEATURE_MODE}" != "metadata" ]; then
  echo "This screen is intended for metadata-only runs; got FEATURE_MODE='${FEATURE_MODE}'." >&2
  exit 2
fi
if [ "${MODEL_STRUCTURE}" != "hierarchical" ]; then
  echo "This screen is intended for hierarchical runs; got MODEL_STRUCTURE='${MODEL_STRUCTURE}'." >&2
  exit 2
fi

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Model structure: ${MODEL_STRUCTURE}"
echo "Hierarchical training mode: ${HIERARCHICAL_TRAINING_MODE}"
echo "Metadata screen configs: ${METADATA_SCREEN_CONFIGS}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

SUMMARY_FILE="$(mktemp)"
echo "run_name,metadata_hidden_dim,metadata_embedding_dim,feature_set,feature_count,val_presence_auroc,val_presence_auprc,val_hotspot_auprc_present_only,val_bin_accuracy,test_presence_auroc,test_presence_auprc,test_hotspot_auprc_present_only,test_bin_accuracy" > "${SUMMARY_FILE}"

SAVE_ARGS=()
if [ "${SAVE_ARTIFACTS}" = "1" ]; then
  SAVE_ARGS=(--save-artifacts)
fi

IFS=';' read -r -a CONFIGS <<< "${METADATA_SCREEN_CONFIGS}"
for CONFIG in "${CONFIGS[@]}"; do
  IFS='|' read -r RUN_NAME METADATA_HIDDEN_DIM METADATA_EMBEDDING_DIM FEATURE_SET <<< "${CONFIG}"
  if [ -z "${RUN_NAME}" ] || [ -z "${METADATA_HIDDEN_DIM}" ] || [ -z "${METADATA_EMBEDDING_DIM}" ] || [ -z "${FEATURE_SET}" ]; then
    echo "Bad METADATA_SCREEN_CONFIGS entry: ${CONFIG}" >&2
    exit 2
  fi

  case "${FEATURE_SET}" in
    base)
      METADATA_FEATURES="${BASE_METADATA_FEATURES}"
      ;;
    doy)
      METADATA_FEATURES="${DOY_METADATA_FEATURES}"
      ;;
    basis)
      METADATA_FEATURES="${BASIS_METADATA_FEATURES}"
      ;;
    *)
      echo "Unknown metadata feature set '${FEATURE_SET}'. Use one of: base, doy, basis." >&2
      exit 2
      ;;
  esac

  read -r -a METADATA_FEATURE_ARRAY <<< "${METADATA_FEATURES}"
  FEATURE_COUNT="${#METADATA_FEATURE_ARRAY[@]}"
  RUN_OUT_DIR="${BASE_OUT_DIR}/${RUN_NAME}"
  RUN_LOG="$(mktemp)"

  echo ""
  echo "######## METADATA_SCREEN_BEGIN ${RUN_NAME} ########"
  echo "metadata_hidden_dim=${METADATA_HIDDEN_DIM} metadata_embedding_dim=${METADATA_EMBEDDING_DIM} feature_set=${FEATURE_SET} feature_count=${FEATURE_COUNT} out_dir=${RUN_OUT_DIR}"
  echo "metadata_features=${METADATA_FEATURES}"

  WANDB_ARGS=()
  if [ "${WANDB}" = "1" ]; then
    export WANDB_MODE
    WANDB_ARGS=(--wandb --wandb-entity "${WANDB_ENTITY}" --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}" --wandb-run-name "${RUN_NAME}" --wandb-group "${WANDB_GROUP}")
    if [ -n "${WANDB_TAGS}" ]; then
      read -r -a WANDB_TAG_ARRAY <<< "${WANDB_TAGS}"
      WANDB_ARGS+=(--wandb-tags "${WANDB_TAG_ARRAY[@]}")
    fi
  fi

  "${PYTHON_BIN}" train_granite_fish_bins.py \
    --manifest-csv "${MANIFEST_CSV}" \
    --out-dir "${RUN_OUT_DIR}" \
    "${SAVE_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
    --skip-sst-summary \
    --feature-mode "${FEATURE_MODE}" \
    --model-structure "${MODEL_STRUCTURE}" \
    --ordinal-loss "${ORDINAL_LOSS}" \
    --hierarchical-training-mode "${HIERARCHICAL_TRAINING_MODE}" \
    --presence-epochs "${PRESENCE_EPOCHS}" \
    --hotspot-epochs "${HOTSPOT_EPOCHS}" \
    --hotspot-quantile "${HOTSPOT_QUANTILE}" \
    --hotspot-loss-weight "${HOTSPOT_LOSS_WEIGHT}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --head-architecture "${HEAD_ARCHITECTURE}" \
    --dropout "${DROPOUT}" \
    --label-smoothing "${LABEL_SMOOTHING}" \
    --val-fraction "${VAL_FRACTION}" \
    --test-fraction "${TEST_FRACTION}" \
    --nan-fill-value "${NAN_FILL_VALUE}" \
    --metadata-hidden-dim "${METADATA_HIDDEN_DIM}" \
    --metadata-embedding-dim "${METADATA_EMBEDDING_DIM}" \
    --metadata-features "${METADATA_FEATURE_ARRAY[@]}" \
    --shared-head-hidden-dim "${SHARED_HEAD_HIDDEN_DIM}" 2>&1 | tee "${RUN_LOG}"

  "${PYTHON_BIN}" -c '
import math
import sys

run_name, hidden_dim, embedding_dim, feature_set, feature_count, path = sys.argv[1:7]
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
values = [run_name, hidden_dim, embedding_dim, feature_set, feature_count]
values.extend("nan" if math.isnan(mean(split, key)) else f"{mean(split, key):.4f}" for split, key in keys)
print(",".join(values))
' "${RUN_NAME}" "${METADATA_HIDDEN_DIM}" "${METADATA_EMBEDDING_DIM}" "${FEATURE_SET}" "${FEATURE_COUNT}" "${RUN_LOG}" >> "${SUMMARY_FILE}"

  echo "######## METADATA_SCREEN_END ${RUN_NAME} ########"
done

echo ""
echo "=== Granite Fish Bin Metadata Screen Summary ==="
cat "${SUMMARY_FILE}"

echo "Job finished: $(date)"
