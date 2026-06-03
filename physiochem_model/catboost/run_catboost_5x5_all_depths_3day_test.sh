#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" physiochem_model/catboost/train_catboost_physiochem.py \
  --input-csv physiochem_model/data/physiochem_combined_all_depths_3day_training_table.csv \
  --feature-mode satellite_5x5 \
  --valid-column valid_fraction_5x5 \
  --min-valid-fraction 0.5 \
  --val-year 2024 \
  --test-year 2025 \
  --iterations "${ITERATIONS:-300}" \
  --learning-rate "${LEARNING_RATE:-0.05}" \
  --depth "${DEPTH:-6}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS:-40}" \
  --verbose-every "${VERBOSE_EVERY:-25}" \
  "$@"
