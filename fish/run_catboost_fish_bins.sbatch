#!/bin/bash
#SBATCH --job-name=cb_fish_bins
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=catboost_fish_bins_%j.out
#SBATCH --error=catboost_fish_bins_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FEATURE_MODE="${FEATURE_MODE:-metadata}"
METADATA_PRESET="${METADATA_PRESET:-catboost}"
ITERATIONS="${ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-50}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
HOTSPOT_QUANTILE="${HOTSPOT_QUANTILE:-0.75}"
SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}"
INPUT_CSV="${INPUT_CSV:-}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_fish_gf_top10_bins_${FEATURE_MODE}}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_fish_fwc_fim_top3_bins_${FEATURE_MODE}}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    OUT_DIR="${OUT_DIR:-model_runs/catboost_fish_crcp_top3_bins_${FEATURE_MODE}}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Metadata preset: ${METADATA_PRESET}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Input CSV override: ${INPUT_CSV:-unset}"
echo "Output dir: ${OUT_DIR}"
echo "Iterations: ${ITERATIONS}"
echo "Save artifacts: ${SAVE_ARTIFACTS}"

SOURCE_ARGS=(--manifest-csv "${MANIFEST_CSV}")
if [ -n "${INPUT_CSV}" ]; then
  SOURCE_ARGS=(--input-csv "${INPUT_CSV}")
fi

SAVE_ARGS=()
if [ "${SAVE_ARTIFACTS}" = "1" ]; then
  SAVE_ARGS=(--save-artifacts)
fi

"${PYTHON_BIN}" train_catboost_fish_bins.py \
  "${SOURCE_ARGS[@]}" \
  --out-dir "${OUT_DIR}" \
  "${SAVE_ARGS[@]}" \
  --feature-mode "${FEATURE_MODE}" \
  --metadata-preset "${METADATA_PRESET}" \
  --iterations "${ITERATIONS}" \
  --learning-rate "${LEARNING_RATE}" \
  --depth "${DEPTH}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
  --verbose-every "${VERBOSE_EVERY}" \
  --val-fraction "${VAL_FRACTION}" \
  --test-fraction "${TEST_FRACTION}" \
  --hotspot-quantile "${HOTSPOT_QUANTILE}"

echo "Job finished: $(date)"
