#!/bin/bash
#SBATCH --job-name=cb_granite_bins
#SBATCH --account=191001-364393
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=catboost_granite_bins_%j.out
#SBATCH --error=catboost_granite_bins_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT:-}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
FEATURE_MODE="${FEATURE_MODE:-all}"
METADATA_PRESET="${METADATA_PRESET:-catboost}"
METADATA_FEATURES="${METADATA_FEATURES:-}"
TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-}"
INCLUDE_ECOLOGY_FEATURES="${INCLUDE_ECOLOGY_FEATURES:-0}"
ECOLOGY_FEATURE_PREFIX="${ECOLOGY_FEATURE_PREFIX:-ecology_pred_}"
ECOLOGY_FEATURES="${ECOLOGY_FEATURES:-}"
ECOLOGY_SELECTION_CSV="${ECOLOGY_SELECTION_CSV:-}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
ITERATIONS="${ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-50}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
SEED="${SEED:-7}"
HOTSPOT_QUANTILE="${HOTSPOT_QUANTILE:-0.75}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
EMBEDDINGS_NPY="${EMBEDDINGS_NPY:-}"
SAVE_EMBEDDINGS_NPY="${SAVE_EMBEDDINGS_NPY:-}"
PREPARE_EMBEDDINGS_ONLY="${PREPARE_EMBEDDINGS_ONLY:-0}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_gf_top10_bins_${FEATURE_MODE}}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_fwc_fim_top3_bins_${FEATURE_MODE}}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_crcp_top3_bins_${FEATURE_MODE}}"
    ;;
  combined|all)
    MANIFEST_CSV="${MANIFEST_CSV:-combined_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_combined_top10_bins_${FEATURE_MODE}}"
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
echo "Metadata preset: ${METADATA_PRESET}"
echo "Metadata features: ${METADATA_FEATURES:-default}"
echo "Target columns file: ${TARGET_COLUMNS_FILE:-auto}"
echo "Include ecology features: ${INCLUDE_ECOLOGY_FEATURES}"
echo "Ecology feature prefix: ${ECOLOGY_FEATURE_PREFIX}"
echo "Ecology features: ${ECOLOGY_FEATURES:-auto}"
echo "Ecology selection CSV: ${ECOLOGY_SELECTION_CSV:-auto}"
echo "Embedding batch size: ${EMBEDDING_BATCH_SIZE}"
echo "Iterations: ${ITERATIONS}"
echo "Seed: ${SEED}"
echo "Save artifacts: ${SAVE_ARTIFACTS}"
echo "Backbone checkpoint: ${BACKBONE_CHECKPOINT:-unset}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "Replace path prefix: ${REPLACE_PATH_PREFIX:-unset}"
echo "Embeddings npy: ${EMBEDDINGS_NPY:-unset}"
echo "Save embeddings npy: ${SAVE_EMBEDDINGS_NPY:-unset}"
echo "Prepare embeddings only: ${PREPARE_EMBEDDINGS_ONLY}"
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
if [ -n "${BACKBONE_CHECKPOINT}" ]; then
  EMBEDDING_ARGS+=(--backbone-checkpoint "${BACKBONE_CHECKPOINT}")
fi
if [ -n "${EMBEDDINGS_NPY}" ]; then
  EMBEDDING_ARGS+=(--embeddings-npy "${EMBEDDINGS_NPY}")
fi
if [ -n "${SAVE_EMBEDDINGS_NPY}" ]; then
  EMBEDDING_ARGS+=(--save-embeddings-npy "${SAVE_EMBEDDINGS_NPY}")
fi
if [ "${PREPARE_EMBEDDINGS_ONLY}" = "1" ]; then
  EMBEDDING_ARGS+=(--prepare-embeddings-only)
fi
SAVE_ARGS=()
if [ "${SAVE_ARTIFACTS}" = "1" ]; then
  SAVE_ARGS=(--save-artifacts)
fi
METADATA_ARGS=()
if [ -n "${METADATA_FEATURES}" ]; then
  read -r -a METADATA_FEATURE_ARRAY <<< "${METADATA_FEATURES}"
  METADATA_ARGS=(--metadata-features "${METADATA_FEATURE_ARRAY[@]}")
fi
TARGET_ARGS=()
if [ -n "${TARGET_COLUMNS_FILE}" ]; then
  TARGET_ARGS=(--target-columns-file "${TARGET_COLUMNS_FILE}")
fi
ECOLOGY_ARGS=(--ecology-feature-prefix "${ECOLOGY_FEATURE_PREFIX}")
if [ "${INCLUDE_ECOLOGY_FEATURES}" = "1" ]; then
  ECOLOGY_ARGS+=(--include-ecology-features)
fi
if [ -n "${ECOLOGY_FEATURES}" ]; then
  read -r -a ECOLOGY_FEATURE_ARRAY <<< "${ECOLOGY_FEATURES}"
  ECOLOGY_ARGS+=(--ecology-features "${ECOLOGY_FEATURE_ARRAY[@]}")
fi
if [ -n "${ECOLOGY_SELECTION_CSV}" ]; then
  ECOLOGY_ARGS+=(--ecology-selection-csv "${ECOLOGY_SELECTION_CSV}")
fi

"${PYTHON_BIN}" train_catboost_granite_bins.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${EMBEDDING_ARGS[@]}" \
  "${SAVE_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  "${METADATA_ARGS[@]}" \
  "${ECOLOGY_ARGS[@]}" \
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
  --seed "${SEED}" \
  --hotspot-quantile "${HOTSPOT_QUANTILE}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Job finished: $(date)"
