#!/bin/bash
#SBATCH --job-name=granite_proper_mae
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=granite_proper_mae_%j.out
#SBATCH --error=granite_proper_mae_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
TILE_MANIFEST_CSV="${TILE_MANIFEST_CSV:-granite_mae_tile_manifest.csv}"
TILE_DIRS="${TILE_DIRS:-../satellite/granite_data/tiles;../satellite/granite_data/tiles 2;../satellite/granite_data/tiles 3;../satellite/granite_data/tiles 4}"
REBUILD_MANIFEST="${REBUILD_MANIFEST:-0}"

# ---------------------------------------------------------------------------
# Preset: conservative | aggressive
#   Pass via environment: PRESET=aggressive sbatch run_granite_proper_mae_pretrain.sbatch
#   Any variable can still be overridden individually on top of a preset.
#
#   Both use the correct MAE (visible tokens only to encoder + transformer decoder).
#   conservative  LoRA rank 8, attention-only, unfreeze last 2 blocks, 4-block decoder
#   aggressive    LoRA rank 32, all layers,    unfreeze last 4 blocks, 6-block decoder
# ---------------------------------------------------------------------------
PRESET="${PRESET:-conservative}"
echo "Preset: ${PRESET}"

if [ "${PRESET}" = "conservative" ]; then
  TUNE_MODE="${TUNE_MODE:-lora_last_n}"
  LORA_RANK="${LORA_RANK:-8}"
  LORA_ALPHA="${LORA_ALPHA:-16}"
  LORA_TARGETS="${LORA_TARGETS:-attention}"
  UNFREEZE_LAST_N="${UNFREEZE_LAST_N:-2}"
  DECODER_DIM="${DECODER_DIM:-256}"
  DECODER_DEPTH="${DECODER_DEPTH:-4}"
  DECODER_HEADS="${DECODER_HEADS:-8}"
  DECODER_DROPOUT="${DECODER_DROPOUT:-0.0}"
  LR="${LR:-1e-4}"
  OUT_DIR="${OUT_DIR:-model_runs/granite_proper_mae_conservative}"
elif [ "${PRESET}" = "aggressive" ]; then
  TUNE_MODE="${TUNE_MODE:-lora_last_n}"
  LORA_RANK="${LORA_RANK:-32}"
  LORA_ALPHA="${LORA_ALPHA:-64}"
  LORA_TARGETS="${LORA_TARGETS:-all}"
  UNFREEZE_LAST_N="${UNFREEZE_LAST_N:-4}"
  DECODER_DIM="${DECODER_DIM:-256}"
  DECODER_DEPTH="${DECODER_DEPTH:-6}"
  DECODER_HEADS="${DECODER_HEADS:-8}"
  DECODER_DROPOUT="${DECODER_DROPOUT:-0.1}"
  LR="${LR:-5e-5}"
  OUT_DIR="${OUT_DIR:-model_runs/granite_proper_mae_aggressive}"
else
  echo "ERROR: Unknown PRESET '${PRESET}'. Use 'conservative' or 'aggressive'." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Shared hyperparameters
# ---------------------------------------------------------------------------
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"

MASK_RATIO="${MASK_RATIO:-0.75}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
LOSS="${LOSS:-mse}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-10}"          # ~15 hrs at 1.5 hrs/epoch with 1.5M tiles, batch 64
MAX_STEPS="${MAX_STEPS:-0}"
MAX_WALL_HOURS="${MAX_WALL_HOURS:-47.5}"
VAL_FRACTION="${VAL_FRACTION:-0.02}"
MAX_TRAIN_TILES="${MAX_TRAIN_TILES:-0}"
MAX_VAL_TILES="${MAX_VAL_TILES:-20000}"

WARMUP_STEPS="${WARMUP_STEPS:-1000}"
LR_SCHEDULE="${LR_SCHEDULE:-cosine}"
GRAD_CLIP_NORM="${GRAD_CLIP_NORM:-1.0}"

LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-50}"
VAL_EVERY_STEPS="${VAL_EVERY_STEPS:-1000}"
VAL_BATCHES="${VAL_BATCHES:-200}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-0}"      # 0 = disabled; saves at epoch boundaries
SAVE_EVERY_MINUTES="${SAVE_EVERY_MINUTES:-0}"  # 0 = disabled; saves at epoch boundaries
SEED="${SEED:-20260616}"

export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Model: ${MODEL_NAME}"
echo "HF_HOME: ${HF_HOME}"
echo "Output dir: ${OUT_DIR}"
echo "Tune mode: ${TUNE_MODE}"
echo "LoRA rank/alpha/targets: ${LORA_RANK} / ${LORA_ALPHA} / ${LORA_TARGETS}"
echo "Unfreeze last N blocks: ${UNFREEZE_LAST_N}"
echo "Decoder: ${DECODER_DEPTH}×${DECODER_DIM}d${DECODER_HEADS}h"
echo "LR: ${LR}  mask_ratio: ${MASK_RATIO}"
echo "Batch: ${BATCH_SIZE}  Epochs: ${EPOCHS}"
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

"${PYTHON_BIN}" continue_pretrain_granite_mae_v2.py \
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
  --decoder-dim "${DECODER_DIM}" \
  --decoder-depth "${DECODER_DEPTH}" \
  --decoder-heads "${DECODER_HEADS}" \
  --decoder-dropout "${DECODER_DROPOUT}" \
  --log-every-steps "${LOG_EVERY_STEPS}" \
  --val-every-steps "${VAL_EVERY_STEPS}" \
  --val-batches "${VAL_BATCHES}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --save-every-minutes "${SAVE_EVERY_MINUTES}" \
  --seed "${SEED}"

echo "Job finished: $(date)"
