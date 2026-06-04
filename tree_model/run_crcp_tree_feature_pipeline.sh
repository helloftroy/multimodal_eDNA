#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
MANIFEST_ARGS="${MANIFEST_ARGS:-}"
PIPELINE_ARGS="${PIPELINE_ARGS:-}"

"$PYTHON_BIN" tree_model/make_crcp_tree_manifest.py \
  --max-days "${MAX_DAYS:-3}" \
  ${MANIFEST_ARGS}

"$PYTHON_BIN" tree_model/run_tree_feature_pipeline.py \
  --manifest-csv tree_model/data/crcp_tree_olci_manifest.csv \
  --out-csv tree_model/data/crcp_tree_training_table.csv \
  --log-csv tree_model/data/crcp_tree_completed_products.csv \
  --failed-csv tree_model/data/crcp_tree_failed_products.csv \
  --download-retries "${DOWNLOAD_RETRIES:-8}" \
  --retry-sleep "${RETRY_SLEEP:-120}" \
  ${PIPELINE_ARGS}
