#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" physiochem_model/train_catboost_physiochem.py \
  --input-csv physiochem_model/data/physiochem_satellite_edna_surface_training_table.csv.gz \
  --feature-mode satellite_edna_5x5 \
  --valid-column valid_fraction_5x5 \
  --min-valid-fraction 0.5 \
  --val-year 2023 \
  --test-year 2024 \
  --iterations 300 \
  --early-stopping-rounds 30 \
  --verbose-every 25
