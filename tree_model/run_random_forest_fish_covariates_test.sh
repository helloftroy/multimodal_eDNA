#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" tree_model/train_random_forest_baseline.py \
  --input-csv tree_model/data/tree_fwc_fim_olci_manifest.csv \
  --feature-mode covariates_only \
  --min-valid-fraction 0 \
  --target-mode "${TARGET_MODE:-log_count}" \
  --n-estimators "${N_ESTIMATORS:-400}" \
  --min-samples-leaf "${MIN_SAMPLES_LEAF:-2}" \
  --n-jobs "${N_JOBS:--1}" \
  "$@"
