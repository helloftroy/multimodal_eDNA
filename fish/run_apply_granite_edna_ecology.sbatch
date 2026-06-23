#!/bin/bash
#SBATCH --job-name=apply_edna_ecology
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=apply_granite_edna_ecology_%j.out
#SBATCH --error=apply_granite_edna_ecology_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
STAGE1_RUN_DIR="${STAGE1_RUN_DIR:-}"
MIN_R2="${MIN_R2:-0.0}"
R2_METRIC="${R2_METRIC:-test}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-}"
EMBEDDINGS_NPY="${EMBEDDINGS_NPY:-}"
TARGET_COLUMNS="${TARGET_COLUMNS:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_CSV="${OUT_CSV:-gf_maxn_top10_granite_manifest_ecology.csv}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_CSV="${OUT_CSV:-fwc_fim_top3_granite_manifest_ecology.csv}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_CSV="${OUT_CSV:-crcp_top3_granite_manifest_ecology.csv}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

if [ -z "${STAGE1_RUN_DIR}" ]; then
  echo "STAGE1_RUN_DIR is required, e.g. model_runs/catboost_granite_edna_ecology_16s_hellinger_all" >&2
  exit 2
fi

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Stage 1 run dir: ${STAGE1_RUN_DIR}"
echo "Output CSV: ${OUT_CSV}"
echo "Min R2: ${MIN_R2}"
echo "R2 metric: ${R2_METRIC}"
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
EMBEDDING_ARGS=()
if [ -n "${EMBEDDINGS_NPY}" ]; then
  EMBEDDING_ARGS=(--embeddings-npy "${EMBEDDINGS_NPY}")
fi
TARGET_ARGS=()
if [ -n "${TARGET_COLUMNS}" ]; then
  read -r -a TARGET_ARRAY <<< "${TARGET_COLUMNS}"
  TARGET_ARGS=(--target-columns "${TARGET_ARRAY[@]}")
fi

"${PYTHON_BIN}" apply_granite_edna_ecology_to_fish.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --stage1-run-dir "${STAGE1_RUN_DIR}" \
  --out-csv "${OUT_CSV}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${EMBEDDING_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  --min-r2 "${MIN_R2}" \
  --r2-metric "${R2_METRIC}" \
  --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Job finished: $(date)"
