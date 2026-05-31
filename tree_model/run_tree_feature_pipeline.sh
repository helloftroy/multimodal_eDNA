#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

FWC_CSV="${FWC_CSV:-../fish/fwc_fim_2016_onward.csv}"
PYTHON_BIN="${PYTHON_BIN:-/Users/hellpark/miniforge3/bin/python}"

"$PYTHON_BIN" make_tree_manifest.py --fwc-csv "${FWC_CSV}"
"$PYTHON_BIN" run_tree_feature_pipeline.py "$@"
