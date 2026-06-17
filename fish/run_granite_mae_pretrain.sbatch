#!/bin/bash
#SBATCH --job-name=granite_mae_pretrain
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=granite_mae_pretrain_%j.out
#SBATCH --error=granite_mae_pretrain_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
OUT_DIR="${OUT_DIR:-model_runs/granite_mae_pretrain_lora}"
TILE_MANIFEST_CSV="${TILE_MANIFEST_CSV:-granite_mae_tile_manifest.csv}"
TILE_DIRS="${TILE_DIRS:-../satellite/granite_data/tiles;../satellite/granite_data/tiles 2;../satellite/granite_data/tiles 3;../satellite/granite_data/tiles 4}"
REBUILD_MANIFEST="${REBUILD_MANIFEST:-0}"

TUNE_MODE="${TUNE_MODE:-lora}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGETS="${LORA_TARGETS:-attention}"
UNFREEZE_LAST_N="${UNFREEZE_LAST_N:-2}"

MASK_RATIO="${MASK_RATIO:-0.75}"
MASK_FILL_VALUE="${MASK_FILL_VALUE:-0.0}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
LOSS="${LOSS:-mse}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-1.0}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_WALL_HOURS="${MAX_WALL_HOURS:-47.5}"
VAL_FRACTION="${VAL_FRACTION:-0.02}"
MAX_TRAIN_TILES="${MAX_TRAIN_TILES:-0}"
MAX_VAL_TILES="${MAX_VAL_TILES:-20000}"

LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
GRAD_CLIP_NORM="${GRAD_CLIP_NORM:-1.0}"
DECODER_HIDDEN_DIM="${DECODER_HIDDEN_DIM:-0}"
DECODER_DROPOUT="${DECODER_DROPOUT:-0.0}"

LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-50}"
VAL_EVERY_STEPS="${VAL_EVERY_STEPS:-1000}"
VAL_BATCHES="${VAL_BATCHES:-50}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-2000}"
SAVE_EVERY_MINUTES="${SAVE_EVERY_MINUTES:-180}"
SEED="${SEED:-20260616}"

export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Model: ${MODEL_NAME}"
echo "HF_HOME: ${HF_HOME}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "Output dir: ${OUT_DIR}"
echo "Tile manifest: ${TILE_MANIFEST_CSV}"
echo "Tile dirs: ${TILE_DIRS}"
echo "Tune mode: ${TUNE_MODE}"
echo "Mask ratio: ${MASK_RATIO}"
echo "Batch size: ${BATCH_SIZE}"
echo "Max steps: ${MAX_STEPS}"
echo "Max wall hours: ${MAX_WALL_HOURS}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
else
  LOCAL_FILE_ARGS=(--no-local-files-only)
fi

MANIFEST_ARGS=()
if [ "${REBUILD_MANIFEST}" = "1" ]; then
  MANIFEST_ARGS=(--rebuild-manifest)
fi

TILE_DIR_ARGS=()
IFS=';' read -r -a TILE_DIR_ARRAY <<< "${TILE_DIRS}"
for TILE_DIR in "${TILE_DIR_ARRAY[@]}"; do
  TILE_DIR_ARGS+=(--tiles-dir "${TILE_DIR}")
done

"${PYTHON_BIN}" continue_pretrain_granite_mae.py \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  --out-dir "${OUT_DIR}" \
  --tile-manifest-csv "${TILE_MANIFEST_CSV}" \
  "${MANIFEST_ARGS[@]}" \
  "${TILE_DIR_ARGS[@]}" \
  --tune-mode "${TUNE_MODE}" \
  --lora-rank "${LORA_RANK}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --lora-targets "${LORA_TARGETS}" \
  --unfreeze-last-n "${UNFREEZE_LAST_N}" \
  --mask-ratio "${MASK_RATIO}" \
  --mask-fill-value "${MASK_FILL_VALUE}" \
  --nan-fill-value "${NAN_FILL_VALUE}" \
  --loss "${LOSS}" \
  --amp-dtype "${AMP_DTYPE}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --epochs "${EPOCHS}" \
  --max-steps "${MAX_STEPS}" \
  --max-wall-hours "${MAX_WALL_HOURS}" \
  --val-fraction "${VAL_FRACTION}" \
  --max-train-tiles "${MAX_TRAIN_TILES}" \
  --max-val-tiles "${MAX_VAL_TILES}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --lr-schedule "${LR_SCHEDULE}" \
  --grad-clip-norm "${GRAD_CLIP_NORM}" \
  --decoder-hidden-dim "${DECODER_HIDDEN_DIM}" \
  --decoder-dropout "${DECODER_DROPOUT}" \
  --log-every-steps "${LOG_EVERY_STEPS}" \
  --val-every-steps "${VAL_EVERY_STEPS}" \
  --val-batches "${VAL_BATCHES}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --save-every-minutes "${SAVE_EVERY_MINUTES}" \
  --seed "${SEED}"

echo "Job finished: $(date)"
