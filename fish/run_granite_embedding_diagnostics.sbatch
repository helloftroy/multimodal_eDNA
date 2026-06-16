#!/bin/bash
#SBATCH --job-name=granite_embed_diag
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=granite_embedding_diagnostics_%j.out
#SBATCH --error=granite_embedding_diagnostics_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
OUT_DIR="${OUT_DIR:-model_runs/granite_embedding_diagnostics}"
SAMPLE_SIZE="${SAMPLE_SIZE:-512}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_PCS="${MAX_PCS:-100}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Sample size: ${SAMPLE_SIZE}"
echo "Batch size: ${BATCH_SIZE}"
echo "Max PCs: ${MAX_PCS}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "Replace path prefix: ${REPLACE_PATH_PREFIX:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi

PATH_ARGS=()
if [ -n "${REPLACE_PATH_PREFIX}" ]; then
  PATH_ARGS=(--replace-path-prefix "${REPLACE_PATH_PREFIX}")
fi
if [ "${REQUIRE_TILES}" = "1" ]; then
  PATH_ARGS+=(--require-tiles)
fi

"${PYTHON_BIN}" diagnose_granite_embeddings.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  --sample-size "${SAMPLE_SIZE}" \
  --batch-size "${BATCH_SIZE}" \
  --max-pcs "${MAX_PCS}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Job finished: $(date)"
