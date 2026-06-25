#!/bin/bash
#SBATCH --job-name=granite_gf_prep
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=granite_gf_prepare_%j.out
#SBATCH --error=granite_gf_prepare_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TOP_N_SPECIES="${TOP_N_SPECIES:-10}"
MAX_DAYS="${MAX_DAYS:-3}"
MAX_KM="${MAX_KM:-15}"
TILE_PROGRESS_EVERY="${TILE_PROGRESS_EVERY:-100000}"

case "${DATASET}" in
  gf|gf_maxn)
    DATASET_TYPE="gf_maxn"
    FISH_CSV="${FISH_CSV:-GF_maxn_1624_061226.csv}"
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    EXTRA_ARGS=(--top-n-species "${TOP_N_SPECIES}")
    ;;
  fwc|fwc_fim)
    DATASET_TYPE="fwc_fim"
    FISH_CSV="${FISH_CSV:-fwc_fim_2016_onward.csv}"
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top10_granite_manifest.csv}"
    EXTRA_ARGS=(--top-n-species "${TOP_N_SPECIES}")
    ;;
  crcp|crcp_long)
    DATASET_TYPE="crcp_long"
    FISH_CSV="${FISH_CSV:-CRCP_Reef_Fish_Surveys_Florida_0941_6202_3050.csv}"
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top10_granite_manifest.csv}"
    EXTRA_ARGS=(--top-n-species "${TOP_N_SPECIES}")
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

TILE_DIR_ARGS=()
for dir in \
  "../satellite/granite_data/tiles" \
  "../satellite/granite_data/tiles 2" \
  "../satellite/granite_data/tiles 3" \
  "../satellite/granite_data/tiles 4"
do
  if [ -d "$dir" ]; then
    TILE_DIR_ARGS+=(--tiles-dir "$dir")
  else
    echo "Skipping missing tile directory: $dir"
  fi
done

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Dataset type: ${DATASET_TYPE}"
echo "Fish CSV: ${FISH_CSV}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Max days: ${MAX_DAYS}"
echo "Max km: ${MAX_KM}"
echo "Tile directory args: ${TILE_DIR_ARGS[*]}"

CMD=(
  "${PYTHON_BIN}" train_granite_fish_head.py
  --fish-csv "${FISH_CSV}" \
  --dataset-type "${DATASET_TYPE}" \
  --max-days "${MAX_DAYS}" \
  --max-km "${MAX_KM}" \
  --matched-manifest-csv "${MANIFEST_CSV}" \
  --tile-progress-every "${TILE_PROGRESS_EVERY}" \
  --prepare-only
)
if [ "${#TILE_DIR_ARGS[@]}" -gt 0 ]; then
  CMD+=("${TILE_DIR_ARGS[@]}")
fi
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

"${CMD[@]}"

echo "Job finished: $(date)"
