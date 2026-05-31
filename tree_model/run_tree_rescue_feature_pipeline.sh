#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/Users/hellpark/miniforge3/bin/python}"

"$PYTHON_BIN" tree_model/run_tree_feature_pipeline.py \
  --manifest-csv tree_model/data/tree_fwc_fim_rescue_olci_manifest.csv \
  --out-csv tree_model/data/tree_rescue_training_table.csv \
  --log-csv tree_model/data/tree_rescue_completed_products.csv \
  --failed-csv tree_model/data/tree_rescue_failed_products.csv \
  --skip-rescued-events \
  --rescue-valid-column valid_fraction_5x5 \
  --rescue-min-valid-fraction 0.5 \
  "$@"
