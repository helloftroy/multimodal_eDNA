#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/Users/hellpark/miniforge3/bin/python}"

"$PYTHON_BIN" tree_model/train_catboost_baseline.py \
  --input-csv tree_model/data/tree_fwc_fim_olci_manifest.csv \
  --feature-mode covariates_only \
  --min-valid-fraction 0 \
  --target-mode "${TARGET_MODE:-presence}" \
  --iterations "${ITERATIONS:-300}" \
  --learning-rate "${LEARNING_RATE:-0.05}" \
  --depth "${DEPTH:-6}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS:-40}" \
  --verbose-every "${VERBOSE_EVERY:-25}" \
  "$@"
