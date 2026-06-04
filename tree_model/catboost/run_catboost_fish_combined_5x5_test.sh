#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" tree_model/catboost/train_catboost_baseline.py \
  --input-csv tree_model/data/tree_combined_training_table.csv \
  --min-valid-fraction "${MIN_VALID_FRACTION:-0.5}" \
  --target-mode "${TARGET_MODE:-log_count}" \
  --iterations "${ITERATIONS:-300}" \
  --learning-rate "${LEARNING_RATE:-0.05}" \
  --depth "${DEPTH:-6}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS:-40}" \
  --verbose-every "${VERBOSE_EVERY:-25}" \
  "$@"
