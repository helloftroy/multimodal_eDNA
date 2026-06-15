#!/bin/bash
#SBATCH --job-name=granite_gf_head
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=granite_gf_head_%j.out
#SBATCH --error=granite_gf_head_%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${REPO_DIR}"

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MANIFEST_CSV="${MANIFEST_CSV:-fish/gf_maxn_top10_granite_manifest.csv}"
OUT_DIR="${OUT_DIR:-fish/model_runs/granite_gf_top10_head}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Epochs: ${EPOCHS}"
echo "Batch size: ${BATCH_SIZE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

"${PYTHON_BIN}" fish/train_granite_fish_head.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --val-fraction "${VAL_FRACTION}"

echo "Job finished: $(date)"
