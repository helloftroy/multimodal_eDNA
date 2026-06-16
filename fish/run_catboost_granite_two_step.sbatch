#!/bin/bash
#SBATCH --job-name=cb_granite_2step
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=catboost_granite_two_step_%j.out
#SBATCH --error=catboost_granite_two_step_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
INCLUDE_METADATA="${INCLUDE_METADATA:-1}"
METADATA_PRESET="${METADATA_PRESET:-catboost}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
CLASSIFIER_ITERATIONS="${CLASSIFIER_ITERATIONS:-500}"
REGRESSOR_ITERATIONS="${REGRESSOR_ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-50}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
EMBEDDINGS_NPY="${EMBEDDINGS_NPY:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_gf_top10_two_step}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_fwc_fim_top3_two_step}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_crcp_top3_two_step}"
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
echo "Output dir: ${OUT_DIR}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "Include metadata: ${INCLUDE_METADATA}"
echo "Metadata preset: ${METADATA_PRESET}"
echo "Embedding batch size: ${EMBEDDING_BATCH_SIZE}"
echo "Classifier iterations: ${CLASSIFIER_ITERATIONS}"
echo "Regressor iterations: ${REGRESSOR_ITERATIONS}"
echo "HF_HOME: ${HF_HOME}"
echo "Replace path prefix: ${REPLACE_PATH_PREFIX:-unset}"
echo "Embeddings npy: ${EMBEDDINGS_NPY:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi

METADATA_ARGS=()
if [ "${INCLUDE_METADATA}" = "1" ]; then
  METADATA_ARGS=(--include-metadata)
fi

PATH_ARGS=()
if [ -n "${REPLACE_PATH_PREFIX}" ]; then
  PATH_ARGS=(--replace-path-prefix "${REPLACE_PATH_PREFIX}")
fi
if [ "${REQUIRE_TILES}" = "1" ]; then
  PATH_ARGS+=(--require-tiles)
fi

EMBEDDING_ARGS=()
if [ -n "${EMBEDDINGS_NPY}" ]; then
  EMBEDDING_ARGS=(--embeddings-npy "${EMBEDDINGS_NPY}")
fi

"${PYTHON_BIN}" train_catboost_granite_two_step.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${METADATA_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${EMBEDDING_ARGS[@]}" \
  --metadata-preset "${METADATA_PRESET}" \
  --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
  --classifier-iterations "${CLASSIFIER_ITERATIONS}" \
  --regressor-iterations "${REGRESSOR_ITERATIONS}" \
  --learning-rate "${LEARNING_RATE}" \
  --depth "${DEPTH}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
  --verbose-every "${VERBOSE_EVERY}" \
  --val-fraction "${VAL_FRACTION}" \
  --test-fraction "${TEST_FRACTION}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Job finished: $(date)"
