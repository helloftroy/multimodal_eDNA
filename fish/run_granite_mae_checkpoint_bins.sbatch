#!/bin/bash
#SBATCH --job-name=granite_mae_bins
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_mae_checkpoint_bins_%j.out
#SBATCH --error=granite_mae_checkpoint_bins_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
CHECKPOINT_DIRS="${CHECKPOINT_DIRS:-model_runs/granite_mae_pretrain_lora;model_runs/granite_mae_pretrain_last2}"
CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-checkpoint_step*.pt}"
INCLUDE_BASE_MODEL="${INCLUDE_BASE_MODEL:-0}"
MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
OUT_DIR="${OUT_DIR:-model_runs/granite_mae_checkpoint_bins}"

FEATURE_MODE="${FEATURE_MODE:-all}"
MODEL_STRUCTURE="${MODEL_STRUCTURE:-single}"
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
TRAIN_BACKBONE="${TRAIN_BACKBONE:-0}"
SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-0}"
METADATA_HIDDEN_DIM="${METADATA_HIDDEN_DIM:-64}"
METADATA_EMBEDDING_DIM="${METADATA_EMBEDDING_DIM:-64}"
METADATA_FEATURES="${METADATA_FEATURES:-}"
POOLING_MODE="${POOLING_MODE:-mean}"
NUM_SPATIAL_TOKENS="${NUM_SPATIAL_TOKENS:-4}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
SEED="${SEED:-7}"
WANDB="${WANDB:-0}"
WANDB_ENTITY="${WANDB_ENTITY:-parkmhelen-national-oceanic-and-atmospheric-administration}"
WANDB_PROJECT="${WANDB_PROJECT:-granite-fish-bins}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_TAGS="${WANDB_TAGS:-mae-checkpoint-bins}"
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Model: ${MODEL_NAME}"
echo "HF_HOME: ${HF_HOME}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "Checkpoint dirs: ${CHECKPOINT_DIRS}"
echo "Checkpoint glob: ${CHECKPOINT_GLOB}"
echo "Include base model: ${INCLUDE_BASE_MODEL}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Model structure: ${MODEL_STRUCTURE}"
echo "Ordinal loss: ${ORDINAL_LOSS}"
echo "Hierarchical training mode: ${HIERARCHICAL_TRAINING_MODE}"
echo "Epochs: ${EPOCHS}"
echo "Batch size: ${BATCH_SIZE}"
echo "Shared head hidden dim: ${SHARED_HEAD_HIDDEN_DIM}"
echo "Metadata hidden dim: ${METADATA_HIDDEN_DIM}"
echo "Metadata embedding dim: ${METADATA_EMBEDDING_DIM}"
echo "Metadata features: ${METADATA_FEATURES:-default}"
echo "Pooling mode: ${POOLING_MODE}"
echo "Number of spatial tokens: ${NUM_SPATIAL_TOKENS}"
echo "W&B: ${WANDB}"
echo "W&B mode: ${WANDB_MODE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi

BASE_ARGS=()
if [ "${INCLUDE_BASE_MODEL}" = "1" ]; then
  BASE_ARGS=(--include-base-model)
fi

TRAIN_ARGS=()
if [ "${TRAIN_BACKBONE}" = "1" ]; then
  TRAIN_ARGS=(--train-backbone)
fi

SAVE_ARGS=()
if [ "${SAVE_ARTIFACTS}" = "1" ]; then
  SAVE_ARGS=(--save-artifacts)
fi
WANDB_ARGS=()
if [ "${WANDB}" = "1" ]; then
  export WANDB_MODE
  WANDB_ARGS=(--wandb --wandb-entity "${WANDB_ENTITY}" --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}")
  if [ -n "${WANDB_GROUP}" ]; then
    WANDB_ARGS+=(--wandb-group "${WANDB_GROUP}")
  fi
  if [ -n "${WANDB_TAGS}" ]; then
    read -r -a WANDB_TAG_ARRAY <<< "${WANDB_TAGS}"
    WANDB_ARGS+=(--wandb-tags "${WANDB_TAG_ARRAY[@]}")
  fi
fi

CHECKPOINT_DIR_ARGS=()
IFS=';' read -r -a CHECKPOINT_DIR_ARRAY <<< "${CHECKPOINT_DIRS}"
for CHECKPOINT_DIR in "${CHECKPOINT_DIR_ARRAY[@]}"; do
  CHECKPOINT_DIR_ARGS+=(--checkpoint-dir "${CHECKPOINT_DIR}")
done
METADATA_ARGS=(--metadata-hidden-dim "${METADATA_HIDDEN_DIM}" --metadata-embedding-dim "${METADATA_EMBEDDING_DIM}")
if [ -n "${METADATA_FEATURES}" ]; then
  read -r -a METADATA_FEATURE_ARRAY <<< "${METADATA_FEATURES}"
  METADATA_ARGS+=(--metadata-features "${METADATA_FEATURE_ARRAY[@]}")
fi

"${PYTHON_BIN}" evaluate_granite_mae_checkpoints_bins.py \
  --python-bin "${PYTHON_BIN}" \
  "${CHECKPOINT_DIR_ARGS[@]}" \
  --checkpoint-glob "${CHECKPOINT_GLOB}" \
  "${BASE_ARGS[@]}" \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${SAVE_ARGS[@]}" \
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
  "${METADATA_ARGS[@]}" \
  --pooling-mode "${POOLING_MODE}" \
  --num-spatial-tokens "${NUM_SPATIAL_TOKENS}" \
  --seed "${SEED}" \
  --shared-head-hidden-dim "${SHARED_HEAD_HIDDEN_DIM}"

echo "Job finished: $(date)"
