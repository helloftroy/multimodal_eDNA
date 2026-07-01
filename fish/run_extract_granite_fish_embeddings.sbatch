#!/bin/bash
#SBATCH --job-name=granite_embed_export
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=extract_granite_fish_embeddings_%j.out
#SBATCH --error=extract_granite_fish_embeddings_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
SAMPLE_SIZE="${SAMPLE_SIZE:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_PCS="${MAX_PCS:-50}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
EXTRA_METADATA_COLUMNS="${EXTRA_METADATA_COLUMNS:-}"
TARGET_COLUMNS="${TARGET_COLUMNS:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_fish_embedding_exports/gf}"
    BUNDLE_NAME="${BUNDLE_NAME:-gf_granite_fish_embeddings_bundle.zip}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_fish_embedding_exports/fwc_fim}"
    BUNDLE_NAME="${BUNDLE_NAME:-fwc_fim_granite_fish_embeddings_bundle.zip}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_fish_embedding_exports/crcp}"
    BUNDLE_NAME="${BUNDLE_NAME:-crcp_granite_fish_embeddings_bundle.zip}"
    ;;
  combined|all)
    MANIFEST_CSV="${MANIFEST_CSV:-combined_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/granite_fish_embedding_exports/combined}"
    BUNDLE_NAME="${BUNDLE_NAME:-combined_granite_fish_embeddings_bundle.zip}"
    TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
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
echo "Bundle name: ${BUNDLE_NAME}"
echo "Sample size: ${SAMPLE_SIZE}"
echo "Batch size: ${BATCH_SIZE}"
echo "Max PCs: ${MAX_PCS}"
echo "Require tiles: ${REQUIRE_TILES}"
echo "Extra metadata columns: ${EXTRA_METADATA_COLUMNS:-none}"
echo "Target columns: ${TARGET_COLUMNS:-infer}"
echo "Target columns file: ${TARGET_COLUMNS_FILE:-none}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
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

EXTRA_METADATA_ARGS=()
if [ -n "${EXTRA_METADATA_COLUMNS}" ]; then
  read -r -a EXTRA_METADATA_ARRAY <<< "${EXTRA_METADATA_COLUMNS}"
  EXTRA_METADATA_ARGS=(--extra-metadata-columns "${EXTRA_METADATA_ARRAY[@]}")
fi

TARGET_ARGS=()
if [ -n "${TARGET_COLUMNS_FILE:-}" ] && [ -f "${TARGET_COLUMNS_FILE}" ]; then
  mapfile -t TARGET_ARRAY < "${TARGET_COLUMNS_FILE}"
  TARGET_ARGS=(--target-columns "${TARGET_ARRAY[@]}")
elif [ -n "${TARGET_COLUMNS}" ]; then
  read -r -a TARGET_ARRAY <<< "${TARGET_COLUMNS}"
  TARGET_ARGS=(--target-columns "${TARGET_ARRAY[@]}")
fi

"${PYTHON_BIN}" extract_granite_fish_embeddings.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --bundle-name "${BUNDLE_NAME}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${EXTRA_METADATA_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  --sample-size "${SAMPLE_SIZE}" \
  --batch-size "${BATCH_SIZE}" \
  --max-pcs "${MAX_PCS}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Bundle ready: ${OUT_DIR}/${BUNDLE_NAME}"
echo "Job finished: $(date)"
