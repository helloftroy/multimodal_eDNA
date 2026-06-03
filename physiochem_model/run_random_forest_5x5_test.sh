#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" physiochem_model/train_random_forest_physiochem.py \
  --input-csv physiochem_model/data/physiochem_combined_surface_training_table.csv \
  --feature-mode satellite_5x5 \
  --valid-column valid_fraction_5x5 \
  --min-valid-fraction 0.5 \
  --n-estimators "${N_ESTIMATORS:-400}" \
  --min-samples-leaf "${MIN_SAMPLES_LEAF:-2}" \
  --n-jobs "${N_JOBS:--1}" \
  "$@"
