#!/bin/bash
# Repeated grouped 5-fold CatBoost CV of the stable NMF solutions (one task per assay × k × CV scheme).
# Submit from this folder in the cluster clone, after `git pull`:
#   python nmf_cv.py --list-tasks          # prints the task count; the array below must match it
#   sbatch --account=191001-364393 --array=0-<N-1> nmf_cv.sbatch
#SBATCH --job-name=nmf_cv
#SBATCH --partition=morrill
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/nmf_cv_%A_%a.out

set -euo pipefail
SCRATCH_ROOT=/scratch/morrill/users/hmp278
# $WORK is predefined on Morrill (/work/morrill), so use our own name; default = folder sbatch was run from
RUN_DIR="${RUN_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
ENV_PREFIX="${SCRATCH_ROOT}/conda_envs/faire-agent"   # shared env per NEW_PROJECT_MORRILL_CONTEXT.md (catboost added by the fish setup job)
export PIP_CACHE_DIR="${SCRATCH_ROOT}/conda_envs/pip_cache"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/xdg_cache"
export MPLCONFIGDIR="${SCRATCH_ROOT}/mpl_cache"
source "${SCRATCH_ROOT}/miniforge3/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"
_actual_prefix="$(python -c 'import sys; print(sys.prefix)')"
if [ "${_actual_prefix}" != "${ENV_PREFIX}" ]; then
  echo "conda activate did not take effect (got ${_actual_prefix})" >&2; exit 2
fi
python -c "import catboost, sklearn" || { echo "catboost/sklearn missing in ${ENV_PREFIX}" >&2; exit 3; }

cd "${RUN_DIR}"
python -u nmf_cv.py --task-id "${SLURM_ARRAY_TASK_ID}" --threads "${SLURM_CPUS_PER_TASK:-8}" \
  --input-dir "${RUN_DIR}/inputs" --out-dir "${RUN_DIR}/outputs"
