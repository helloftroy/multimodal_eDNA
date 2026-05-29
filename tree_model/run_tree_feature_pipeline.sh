#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

FWC_CSV="${FWC_CSV:-../fish/fwc_fim_2016_onward.csv}"

python3 make_tree_manifest.py --fwc-csv "${FWC_CSV}"
python3 run_tree_feature_pipeline.py "$@"
