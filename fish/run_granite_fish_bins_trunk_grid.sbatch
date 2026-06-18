#!/bin/bash
#SBATCH --job-name=granite_trunk_grid
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_fish_bins_trunk_grid_%j.out
#SBATCH --error=granite_fish_bins_trunk_grid_%j.err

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
HOTSPOT_QUANTILE="${HOTSPOT_QUANTILE:-0.75}"
HOTSPOT_LOSS_WEIGHT="${HOTSPOT_LOSS_WEIGHT:-1.0}"
EPOCHS="${EPOCHS:-20}"
PRESENCE_EPOCHS="${PRESENCE_EPOCHS:-0}"
HOTSPOT_EPOCHS="${HOTSPOT_EPOCHS:-0}"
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
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT:-}"
WANDB="${WANDB:-1}"
WANDB_ENTITY="${WANDB_ENTITY:-parkmhelen-national-oceanic-and-atmospheric-administration}"
WANDB_PROJECT="${WANDB_PROJECT:-granite-fish-bins}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_GROUP="${WANDB_GROUP:-trunk_grid_${DATASET}_${FEATURE_MODE}}"
WANDB_TAGS="${WANDB_TAGS:-trunk-grid}"
TRUNK_DIMS="${TRUNK_DIMS:-64 128 256 384}"
TRAINING_MODES="${TRAINING_MODES:-joint presence_then_hotspot}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_bins_trunk_grid_${FEATURE_MODE}}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_bins_trunk_grid_${FEATURE_MODE}}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_bins_trunk_grid_${FEATURE_MODE}}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Training modes: ${TRAINING_MODES}"
echo "Shared trunk dims: ${TRUNK_DIMS}"
echo "Require finite SST: ${REQUIRE_FINITE_SST}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

SUMMARY_FILE="$(mktemp)"
echo "run_name,training_mode,shared_head_hidden_dim,val_presence_auroc,val_presence_auprc,val_hotspot_auprc_present_only,val_bin_accuracy,test_presence_auroc,test_presence_auprc,test_hotspot_auprc_present_only,test_bin_accuracy" > "${SUMMARY_FILE}"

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

for MODE in ${TRAINING_MODES}; do
  for TRUNK_DIM in ${TRUNK_DIMS}; do
    RUN_NAME="${MODE}_trunk${TRUNK_DIM}"
    RUN_OUT_DIR="${BASE_OUT_DIR}/${RUN_NAME}"
    RUN_LOG="$(mktemp)"

    echo ""
    echo "######## TRUNK_GRID_BEGIN ${RUN_NAME} ########"
    echo "training_mode=${MODE} shared_head_hidden_dim=${TRUNK_DIM} out_dir=${RUN_OUT_DIR}"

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
      --hierarchical-training-mode "${MODE}" \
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
      --shared-head-hidden-dim "${TRUNK_DIM}" 2>&1 | tee "${RUN_LOG}"

    "${PYTHON_BIN}" -c '
import math
import sys

run_name, mode, trunk_dim, path = sys.argv[1:5]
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
values = [run_name, mode, trunk_dim]
values.extend("nan" if math.isnan(mean(split, key)) else f"{mean(split, key):.4f}" for split, key in keys)
print(",".join(values))
' "${RUN_NAME}" "${MODE}" "${TRUNK_DIM}" "${RUN_LOG}" >> "${SUMMARY_FILE}"

    echo "######## TRUNK_GRID_END ${RUN_NAME} ########"
  done
done

echo ""
echo "=== Granite Fish Bin Shared Trunk Grid Summary ==="
cat "${SUMMARY_FILE}"

echo "Job finished: $(date)"
