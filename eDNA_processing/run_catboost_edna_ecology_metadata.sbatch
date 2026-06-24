#!/bin/bash
#SBATCH --job-name=cb_edna_meta
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=catboost_edna_ecology_metadata_%j.out
#SBATCH --error=catboost_edna_ecology_metadata_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

ASSAY="${ASSAY:-16s}"
TRANSFORM="${TRANSFORM:-hellinger}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FEATURE_MODE="metadata"
METADATA_PRESET="${METADATA_PRESET:-ecology}"
ITERATIONS="${ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-50}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
SAVE_MODELS="${SAVE_MODELS:-1}"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-0}"
TARGET_COLUMNS="${TARGET_COLUMNS:-}"
MANIFEST_CSV="${MANIFEST_CSV:-edna_ecology_metadata_${ASSAY}_${TRANSFORM}_manifest.csv}"
OUT_DIR="${OUT_DIR:-model_runs/catboost_edna_ecology_metadata_${ASSAY}_${TRANSFORM}_${METADATA_PRESET}}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Assay/transform: ${ASSAY}/${TRANSFORM}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Metadata preset: ${METADATA_PRESET}"
echo "Iterations: ${ITERATIONS}"
echo "Save models: ${SAVE_MODELS}"
echo "Save predictions: ${SAVE_PREDICTIONS}"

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

"${PYTHON_BIN}" train_catboost_granite_edna_ecology.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  "${SAVE_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  --feature-mode "${FEATURE_MODE}" \
  --metadata-preset "${METADATA_PRESET}" \
  --iterations "${ITERATIONS}" \
  --learning-rate "${LEARNING_RATE}" \
  --depth "${DEPTH}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
  --verbose-every "${VERBOSE_EVERY}" \
  --val-fraction "${VAL_FRACTION}" \
  --test-fraction "${TEST_FRACTION}"

echo "Job finished: $(date)"
