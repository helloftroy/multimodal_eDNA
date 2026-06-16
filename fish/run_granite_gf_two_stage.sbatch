#!/bin/bash
#SBATCH --job-name=granite_gf_2stage
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=granite_gf_two_stage_%j.out
#SBATCH --error=granite_gf_two_stage_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
INCLUDE_METADATA="${INCLUDE_METADATA:-0}"
METADATA_ONLY="${METADATA_ONLY:-0}"
OPTIMIZE_THRESHOLDS="${OPTIMIZE_THRESHOLDS:-0}"
ABUNDANCE_LOSS_WEIGHT="${ABUNDANCE_LOSS_WEIGHT:-1.0}"
ABUNDANCE_LOSS_WEIGHT_GRID="${ABUNDANCE_LOSS_WEIGHT_GRID:-}"
REPORT_THRESHOLD_GRID="${REPORT_THRESHOLD_GRID:-0}"
SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    if [ "${METADATA_ONLY}" = "1" ]; then
      OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_two_stage_metadata_only}"
    else
      OUT_DIR="${OUT_DIR:-model_runs/granite_gf_top10_two_stage}"
    fi
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    if [ "${METADATA_ONLY}" = "1" ]; then
      OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_two_stage_metadata_only}"
    else
      OUT_DIR="${OUT_DIR:-model_runs/granite_fwc_fim_top3_two_stage}"
    fi
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    if [ "${METADATA_ONLY}" = "1" ]; then
      OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_two_stage_metadata_only}"
    else
      OUT_DIR="${OUT_DIR:-model_runs/granite_crcp_top3_two_stage}"
    fi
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
echo "Epochs: ${EPOCHS}"
echo "Batch size: ${BATCH_SIZE}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "Include metadata: ${INCLUDE_METADATA}"
echo "Metadata only: ${METADATA_ONLY}"
echo "Optimize thresholds: ${OPTIMIZE_THRESHOLDS}"
echo "Abundance loss weight: ${ABUNDANCE_LOSS_WEIGHT}"
echo "Abundance loss weight grid: ${ABUNDANCE_LOSS_WEIGHT_GRID:-unset}"
echo "Report threshold grid: ${REPORT_THRESHOLD_GRID}"
echo "Shared head hidden dim: ${SHARED_HEAD_HIDDEN_DIM:-auto}"
echo "HF_HOME: ${HF_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi
METADATA_ARGS=()
if [ "${INCLUDE_METADATA}" = "1" ]; then
  METADATA_ARGS=(--include-metadata)
fi
if [ "${METADATA_ONLY}" = "1" ]; then
  METADATA_ARGS=(--metadata-only)
fi
THRESHOLD_ARGS=()
if [ "${OPTIMIZE_THRESHOLDS}" = "1" ]; then
  THRESHOLD_ARGS=(--optimize-thresholds)
fi
if [ "${REPORT_THRESHOLD_GRID}" = "1" ]; then
  THRESHOLD_ARGS+=(--report-threshold-grid)
fi
ABUNDANCE_ARGS=(--abundance-loss-weight "${ABUNDANCE_LOSS_WEIGHT}")
if [ -n "${ABUNDANCE_LOSS_WEIGHT_GRID}" ]; then
  read -r -a ABUNDANCE_GRID_VALUES <<< "${ABUNDANCE_LOSS_WEIGHT_GRID}"
  ABUNDANCE_ARGS+=(--abundance-loss-weight-grid "${ABUNDANCE_GRID_VALUES[@]}")
fi
if [ -n "${SHARED_HEAD_HIDDEN_DIM}" ]; then
  ABUNDANCE_ARGS+=(--shared-head-hidden-dim "${SHARED_HEAD_HIDDEN_DIM}")
fi

"${PYTHON_BIN}" train_granite_fish_two_stage.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${METADATA_ARGS[@]}" \
  "${THRESHOLD_ARGS[@]}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --val-fraction "${VAL_FRACTION}" \
  "${ABUNDANCE_ARGS[@]}"

echo "Job finished: $(date)"
