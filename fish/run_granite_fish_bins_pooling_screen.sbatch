#!/bin/bash
#SBATCH --job-name=granite_pooling
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_fish_bins_pooling_screen_%j.out
#SBATCH --error=granite_fish_bins_pooling_screen_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
FEATURE_MODE="${FEATURE_MODE:-satellite}"
MODEL_STRUCTURE="${MODEL_STRUCTURE:-hierarchical}"
ORDINAL_LOSS="${ORDINAL_LOSS:-ce}"
HIERARCHICAL_TRAINING_MODE="${HIERARCHICAL_TRAINING_MODE:-joint}"
PRESENCE_EPOCHS="${PRESENCE_EPOCHS:-0}"
HOTSPOT_EPOCHS="${HOTSPOT_EPOCHS:-0}"
HOTSPOT_QUANTILE="${HOTSPOT_QUANTILE:-0.75}"
HOTSPOT_LOSS_WEIGHT="${HOTSPOT_LOSS_WEIGHT:-1.0}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-16}"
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
REQUIRE_FINITE_SST="${REQUIRE_FINITE_SST:-0}"
SST_CHANNEL_INDEX="${SST_CHANNEL_INDEX:--1}"
TRAIN_BACKBONE="${TRAIN_BACKBONE:-0}"
SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-0}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT:-}"
WANDB="${WANDB:-1}"
WANDB_ENTITY="${WANDB_ENTITY:-parkmhelen-national-oceanic-and-atmospheric-administration}"
WANDB_PROJECT="${WANDB_PROJECT:-granite-fish-bins}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_GROUP="${WANDB_GROUP:-pooling_screen_${DATASET}_${MODEL_STRUCTURE}_${FEATURE_MODE}}"
WANDB_TAGS="${WANDB_TAGS:-pooling-screen}"
POOLING_CONFIGS="${POOLING_CONFIGS:-mean|mean|4;attention|attention|4;spatial4|spatial_tokens|4;spatial8|spatial_tokens|8;spatial16|spatial_tokens|16}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_bins_pooling_screen_${MODEL_STRUCTURE}_${FEATURE_MODE}}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_bins_pooling_screen_${MODEL_STRUCTURE}_${FEATURE_MODE}}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_bins_pooling_screen_${MODEL_STRUCTURE}_${FEATURE_MODE}}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

if [ "${FEATURE_MODE}" != "satellite" ]; then
  echo "This screen is intended for satellite-only runs; got FEATURE_MODE='${FEATURE_MODE}'." >&2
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
echo "Pooling configs: ${POOLING_CONFIGS}"
echo "Shared head hidden dim: ${SHARED_HEAD_HIDDEN_DIM}"
echo "Require finite SST: ${REQUIRE_FINITE_SST}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

SUMMARY_FILE="$(mktemp)"
echo "run_name,pooling_mode,num_spatial_tokens,val_presence_auroc,val_presence_auprc,val_hotspot_auprc_present_only,val_bin_accuracy,test_presence_auroc,test_presence_auprc,test_hotspot_auprc_present_only,test_bin_accuracy" > "${SUMMARY_FILE}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi
TRAIN_ARGS=()
if [ "${TRAIN_BACKBONE}" = "1" ]; then
  TRAIN_ARGS=(--train-backbone)
fi
SAVE_ARGS=()
if [ "${SAVE_ARTIFACTS}" = "1" ]; then
  SAVE_ARGS=(--save-artifacts)
fi
CHECKPOINT_ARGS=()
if [ -n "${BACKBONE_CHECKPOINT}" ]; then
  CHECKPOINT_ARGS=(--backbone-checkpoint "${BACKBONE_CHECKPOINT}")
fi
SST_ARGS=(--sst-channel-index "${SST_CHANNEL_INDEX}")
if [ "${REQUIRE_FINITE_SST}" = "1" ]; then
  SST_ARGS+=(--require-finite-sst)
fi

IFS=';' read -r -a CONFIGS <<< "${POOLING_CONFIGS}"
for CONFIG in "${CONFIGS[@]}"; do
  IFS='|' read -r RUN_NAME POOLING_MODE NUM_SPATIAL_TOKENS <<< "${CONFIG}"
  if [ -z "${RUN_NAME}" ] || [ -z "${POOLING_MODE}" ] || [ -z "${NUM_SPATIAL_TOKENS}" ]; then
    echo "Bad POOLING_CONFIGS entry: ${CONFIG}" >&2
    exit 2
  fi

  RUN_OUT_DIR="${BASE_OUT_DIR}/${RUN_NAME}"
  RUN_LOG="$(mktemp)"

  echo ""
  echo "######## POOLING_SCREEN_BEGIN ${RUN_NAME} ########"
  echo "pooling_mode=${POOLING_MODE} num_spatial_tokens=${NUM_SPATIAL_TOKENS} out_dir=${RUN_OUT_DIR}"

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
    --model-name "${MODEL_NAME}" \
    "${LOCAL_FILE_ARGS[@]}" \
    "${TRAIN_ARGS[@]}" \
    "${SAVE_ARGS[@]}" \
    "${CHECKPOINT_ARGS[@]}" \
    "${SST_ARGS[@]}" \
    "${WANDB_ARGS[@]}" \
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
    --shared-head-hidden-dim "${SHARED_HEAD_HIDDEN_DIM}" \
    --pooling-mode "${POOLING_MODE}" \
    --num-spatial-tokens "${NUM_SPATIAL_TOKENS}" 2>&1 | tee "${RUN_LOG}"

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

  echo "######## POOLING_SCREEN_END ${RUN_NAME} ########"
done

echo ""
echo "=== Granite Fish Bin Pooling Screen Summary ==="
cat "${SUMMARY_FILE}"

echo "Job finished: $(date)"
