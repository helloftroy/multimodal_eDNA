#!/bin/bash
#SBATCH --job-name=granite_bins
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=granite_fish_bins_%j.out
#SBATCH --error=granite_fish_bins_%j.err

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
METADATA_HIDDEN_DIM="${METADATA_HIDDEN_DIM:-64}"
METADATA_EMBEDDING_DIM="${METADATA_EMBEDDING_DIM:-64}"
METADATA_FEATURES="${METADATA_FEATURES:-}"
TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-}"
ECOLOGY_FUSION_MODE="${ECOLOGY_FUSION_MODE:-none}"
ECOLOGY_FEATURE_PREFIX="${ECOLOGY_FEATURE_PREFIX:-ecology_pred_}"
ECOLOGY_FEATURES="${ECOLOGY_FEATURES:-}"
ECOLOGY_SELECTION_CSV="${ECOLOGY_SELECTION_CSV:-}"
ECOLOGY_HIDDEN_DIM="${ECOLOGY_HIDDEN_DIM:-64}"
ECOLOGY_EMBEDDING_DIM="${ECOLOGY_EMBEDDING_DIM:-64}"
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
POOLING_MODE="${POOLING_MODE:-mean}"
NUM_SPATIAL_TOKENS="${NUM_SPATIAL_TOKENS:-4}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT:-}"
WANDB="${WANDB:-0}"
WANDB_ENTITY="${WANDB_ENTITY:-parkmhelen-national-oceanic-and-atmospheric-administration}"
WANDB_PROJECT="${WANDB_PROJECT:-granite-fish-bins}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_TAGS="${WANDB_TAGS:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_bins_${MODEL_STRUCTURE}_${ORDINAL_LOSS}_${FEATURE_MODE}}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_bins_${MODEL_STRUCTURE}_${ORDINAL_LOSS}_${FEATURE_MODE}}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_bins_${MODEL_STRUCTURE}_${ORDINAL_LOSS}_${FEATURE_MODE}}"
    ;;
  combined|all)
    MANIFEST_CSV="${MANIFEST_CSV:-combined_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_combined_top10_bins_${MODEL_STRUCTURE}_${ORDINAL_LOSS}_${FEATURE_MODE}}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp, combined." >&2
    exit 2
    ;;
esac

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Model structure: ${MODEL_STRUCTURE}"
echo "Ordinal loss: ${ORDINAL_LOSS}"
echo "Hierarchical training mode: ${HIERARCHICAL_TRAINING_MODE}"
echo "Presence epochs: ${PRESENCE_EPOCHS}"
echo "Hotspot epochs: ${HOTSPOT_EPOCHS}"
echo "Hotspot quantile: ${HOTSPOT_QUANTILE}"
echo "Head architecture: ${HEAD_ARCHITECTURE}"
echo "Metadata hidden dim: ${METADATA_HIDDEN_DIM}"
echo "Metadata embedding dim: ${METADATA_EMBEDDING_DIM}"
echo "Metadata features: ${METADATA_FEATURES:-default}"
echo "Target columns file: ${TARGET_COLUMNS_FILE:-auto}"
echo "Ecology fusion mode: ${ECOLOGY_FUSION_MODE}"
echo "Ecology feature prefix: ${ECOLOGY_FEATURE_PREFIX}"
echo "Ecology features: ${ECOLOGY_FEATURES:-auto}"
echo "Ecology selection CSV: ${ECOLOGY_SELECTION_CSV:-auto}"
echo "Ecology hidden dim: ${ECOLOGY_HIDDEN_DIM}"
echo "Ecology embedding dim: ${ECOLOGY_EMBEDDING_DIM}"
echo "Pooling mode: ${POOLING_MODE}"
echo "Number of spatial tokens: ${NUM_SPATIAL_TOKENS}"
echo "Dropout: ${DROPOUT}"
echo "Label smoothing: ${LABEL_SMOOTHING}"
echo "Require finite SST: ${REQUIRE_FINITE_SST}"
echo "SST channel index: ${SST_CHANNEL_INDEX}"
echo "Save artifacts: ${SAVE_ARTIFACTS}"
echo "Backbone checkpoint: ${BACKBONE_CHECKPOINT:-unset}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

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
METADATA_ARGS=(--metadata-hidden-dim "${METADATA_HIDDEN_DIM}" --metadata-embedding-dim "${METADATA_EMBEDDING_DIM}")
if [ -n "${METADATA_FEATURES}" ]; then
  read -r -a METADATA_FEATURE_ARRAY <<< "${METADATA_FEATURES}"
  METADATA_ARGS+=(--metadata-features "${METADATA_FEATURE_ARRAY[@]}")
fi
TARGET_ARGS=()
if [ -n "${TARGET_COLUMNS_FILE}" ]; then
  TARGET_ARGS=(--target-columns-file "${TARGET_COLUMNS_FILE}")
fi
ECOLOGY_ARGS=(
  --ecology-fusion-mode "${ECOLOGY_FUSION_MODE}"
  --ecology-feature-prefix "${ECOLOGY_FEATURE_PREFIX}"
  --ecology-hidden-dim "${ECOLOGY_HIDDEN_DIM}"
  --ecology-embedding-dim "${ECOLOGY_EMBEDDING_DIM}"
)
if [ -n "${ECOLOGY_FEATURES}" ]; then
  read -r -a ECOLOGY_FEATURE_ARRAY <<< "${ECOLOGY_FEATURES}"
  ECOLOGY_ARGS+=(--ecology-features "${ECOLOGY_FEATURE_ARRAY[@]}")
fi
if [ -n "${ECOLOGY_SELECTION_CSV}" ]; then
  ECOLOGY_ARGS+=(--ecology-selection-csv "${ECOLOGY_SELECTION_CSV}")
fi
WANDB_ARGS=()
if [ "${WANDB}" = "1" ]; then
  export WANDB_MODE
  WANDB_ARGS=(--wandb --wandb-entity "${WANDB_ENTITY}" --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}")
  if [ -n "${WANDB_RUN_NAME}" ]; then
    WANDB_ARGS+=(--wandb-run-name "${WANDB_RUN_NAME}")
  fi
  if [ -n "${WANDB_GROUP}" ]; then
    WANDB_ARGS+=(--wandb-group "${WANDB_GROUP}")
  fi
  if [ -n "${WANDB_TAGS}" ]; then
    read -r -a WANDB_TAG_ARRAY <<< "${WANDB_TAGS}"
    WANDB_ARGS+=(--wandb-tags "${WANDB_TAG_ARRAY[@]}")
  fi
fi

"${PYTHON_BIN}" train_granite_fish_bins.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${SAVE_ARGS[@]}" \
  "${CHECKPOINT_ARGS[@]}" \
  "${SST_ARGS[@]}" \
  "${METADATA_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  "${ECOLOGY_ARGS[@]}" \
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
  --num-spatial-tokens "${NUM_SPATIAL_TOKENS}"

echo "Job finished: $(date)"
