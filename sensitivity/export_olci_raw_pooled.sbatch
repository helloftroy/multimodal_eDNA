#!/bin/bash
# Export olci_raw_pooled features for the eDNA rows from the raw OLCI tiles on Morrill (CPU, numpy only).
#   sbatch --account=191001-364393 export_olci_raw_pooled.sbatch
#   (no setup needed) Finds every */satellite/granite_data/tiles* folder under SEARCH_ROOT (default: your scratch).
#   Override with --export=ALL,SEARCH_ROOT=/some/dir
#SBATCH --job-name=olci_export
#SBATCH --partition=morrill
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=olci_export_%j.out

set -euo pipefail
SCRATCH_ROOT=/scratch/morrill/users/hmp278
# $WORK is predefined on Morrill (/work/morrill), so use our own name; default = folder sbatch was run from
RUN_DIR="${RUN_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/xdg_cache"
source "${SCRATCH_ROOT}/miniforge3/etc/profile.d/conda.sh"
ENV_PREFIX="${SCRATCH_ROOT}/conda_envs/faire-agent"   # numpy + pandas only
conda activate "${ENV_PREFIX}"
_actual_prefix="$(python -c 'import sys; print(sys.prefix)')"
if [ "${_actual_prefix}" != "${ENV_PREFIX}" ]; then
  echo "conda activate did not take effect (got ${_actual_prefix})" >&2; exit 2
fi

cd "${RUN_DIR}"
SEARCH_ROOT="${SEARCH_ROOT:-${SCRATCH_ROOT}}"
mapfile -t TILE_DIRS < <(find "${SEARCH_ROOT}" -maxdepth 7 -type d -path "*/granite_data/tiles*" -prune 2>/dev/null)
echo "tile folders found: ${#TILE_DIRS[@]}"; printf '  %s\n' "${TILE_DIRS[@]}"
if [ "${#TILE_DIRS[@]}" -eq 0 ]; then echo "no granite_data/tiles* folders under ${SEARCH_ROOT}" >&2; exit 4; fi
python -u export_olci_raw_pooled.py --tiles-root "${TILE_DIRS[@]}" \
  --input "${RUN_DIR}/olci_export_tiles.csv" --output "${RUN_DIR}/olci_raw_pooled_features.csv"
