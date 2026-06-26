#!/bin/bash
#SBATCH --job-name=cb_granite_edna
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=catboost_granite_edna_ecology_%j.out
#SBATCH --error=catboost_granite_edna_ecology_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

ASSAY="${ASSAY:-16s}"
TRANSFORM="${TRANSFORM:-hellinger}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
FEATURE_MODE="${FEATURE_MODE:-all}"
METADATA_PRESET="${METADATA_PRESET:-basis256}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
ITERATIONS="${ITERATIONS:-500}"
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
SAVE_MODELS="${SAVE_MODELS:-1}"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-0}"
TARGET_COLUMNS="${TARGET_COLUMNS:-}"
INCLUDE_PHYS_TARGETS="${INCLUDE_PHYS_TARGETS:-1}"
INCLUDE_PC_TARGETS="${INCLUDE_PC_TARGETS:-1}"
INCLUDE_NMF_TARGETS="${INCLUDE_NMF_TARGETS:-0}"
MANIFEST_CSV="${MANIFEST_CSV:-edna_granite_ecology_${ASSAY}_${TRANSFORM}_manifest.csv}"
OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_edna_ecology_${ASSAY}_${TRANSFORM}_${FEATURE_MODE}}"
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Assay/transform: ${ASSAY}/${TRANSFORM}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Metadata preset: ${METADATA_PRESET}"
echo "Embedding batch size: ${EMBEDDING_BATCH_SIZE}"
echo "Iterations: ${ITERATIONS}"
echo "Save models: ${SAVE_MODELS}"
echo "Save predictions: ${SAVE_PREDICTIONS}"
echo "Include phys targets: ${INCLUDE_PHYS_TARGETS}"
echo "Include PC targets: ${INCLUDE_PC_TARGETS}"
echo "Include NMF targets: ${INCLUDE_NMF_TARGETS}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "Replace path prefix: ${REPLACE_PATH_PREFIX:-unset}"
echo "Embeddings npy: ${EMBEDDINGS_NPY:-unset}"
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

EMBEDDING_ARGS=()
if [ -n "${EMBEDDINGS_NPY}" ]; then
  EMBEDDING_ARGS=(--embeddings-npy "${EMBEDDINGS_NPY}")
fi

SAVE_ARGS=()
if [ "${SAVE_MODELS}" = "1" ]; then
  SAVE_ARGS+=(--save-models)
fi
if [ "${SAVE_PREDICTIONS}" = "1" ]; then
  SAVE_ARGS+=(--save-predictions)
fi

TARGET_ARGS=()
if [ -n "${TARGET_COLUMNS}" ]; then
  read -r -a TARGET_ARRAY <<< "${TARGET_COLUMNS}"
  TARGET_ARGS=(--target-columns "${TARGET_ARRAY[@]}")
fi
if [ "${INCLUDE_PHYS_TARGETS}" = "0" ]; then
  TARGET_ARGS+=(--no-include-phys-targets)
fi
if [ "${INCLUDE_PC_TARGETS}" = "0" ]; then
  TARGET_ARGS+=(--no-include-pc-targets)
fi
if [ "${INCLUDE_NMF_TARGETS}" = "1" ]; then
  TARGET_ARGS+=(--include-nmf-targets)
fi

"${PYTHON_BIN}" train_catboost_granite_edna_ecology.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${EMBEDDING_ARGS[@]}" \
  "${SAVE_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  --feature-mode "${FEATURE_MODE}" \
  --metadata-preset "${METADATA_PRESET}" \
  --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
  --iterations "${ITERATIONS}" \
  --learning-rate "${LEARNING_RATE}" \
  --depth "${DEPTH}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
  --verbose-every "${VERBOSE_EVERY}" \
  --val-fraction "${VAL_FRACTION}" \
  --test-fraction "${TEST_FRACTION}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Job finished: $(date)"
