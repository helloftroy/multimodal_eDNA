#!/bin/bash
#SBATCH --job-name=granite_gf_prep
#SBATCH --partition=service
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=granite_gf_prepare_%j.out
#SBATCH --error=granite_gf_prepare_%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${REPO_DIR}"

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
FISH_CSV="${FISH_CSV:-fish/GF_maxn_1624_061226.csv}"
MANIFEST_CSV="${MANIFEST_CSV:-fish/gf_maxn_top10_granite_manifest.csv}"
TOP_N_SPECIES="${TOP_N_SPECIES:-10}"
MAX_DAYS="${MAX_DAYS:-3}"
MAX_KM="${MAX_KM:-15}"
TILE_PROGRESS_EVERY="${TILE_PROGRESS_EVERY:-100000}"

TILE_DIR_ARGS=()
for dir in \
  "satellite/granite_data/tiles" \
  "satellite/granite_data/tiles 2" \
  "satellite/granite_data/tiles 3" \
  "satellite/granite_data/tiles 4"
do
  if [ -d "$dir" ]; then
    TILE_DIR_ARGS+=(--tiles-dir "$dir")
  else
    echo "Skipping missing tile directory: $dir"
  fi
done

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Fish CSV: ${FISH_CSV}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Top N species: ${TOP_N_SPECIES}"
echo "Max days: ${MAX_DAYS}"
echo "Max km: ${MAX_KM}"
echo "Tile directory args: ${TILE_DIR_ARGS[*]}"

"${PYTHON_BIN}" fish/train_granite_fish_head.py \
  --fish-csv "${FISH_CSV}" \
  --dataset-type gf_maxn \
  "${TILE_DIR_ARGS[@]}" \
  --top-n-species "${TOP_N_SPECIES}" \
  --max-days "${MAX_DAYS}" \
  --max-km "${MAX_KM}" \
  --matched-manifest-csv "${MANIFEST_CSV}" \
  --tile-progress-every "${TILE_PROGRESS_EVERY}" \
  --prepare-only

echo "Job finished: $(date)"
