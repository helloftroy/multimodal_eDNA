#!/bin/bash
# Fish feature-set CV (combined GF + CRCP + FWC-FIM; 4 feature sets × 3 schemes × 3 repeats × 5 folds).
# 27 array tasks = (scheme, repeat, program); list them with: python fish_feature_set_cv.py --list-tasks
#   setup (once, needs internet; pip-installs catboost/scikit-learn into faire-agent only if missing):  sbatch --account=191001-364393 --partition=service --array=0 --export=ALL,MODE=setup fish_feature_set_cv.sbatch
#   run:                           sbatch --account=191001-364393 fish_feature_set_cv.sbatch
#SBATCH --job-name=fish_fs_cv
#SBATCH --partition=morrill
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --array=0-26
#SBATCH --output=fish_fs_cv_%A_%a.out

set -euo pipefail
SCRATCH_ROOT=/scratch/morrill/users/hmp278
# $WORK is predefined on Morrill (/work/morrill), so use our own name; default = folder sbatch was run from
RUN_DIR="${RUN_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
ENV_PREFIX="${SCRATCH_ROOT}/conda_envs/faire-agent"   # shared env per NEW_PROJECT_MORRILL_CONTEXT.md; activate by full path
export PIP_CACHE_DIR="${SCRATCH_ROOT}/conda_envs/pip_cache"
export CONDA_PKGS_DIRS="${SCRATCH_ROOT}/conda_envs/conda_pkgs"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/xdg_cache"
export MPLCONFIGDIR="${SCRATCH_ROOT}/mpl_cache"
source "${SCRATCH_ROOT}/miniforge3/etc/profile.d/conda.sh"

MODE="${MODE:-run}"
conda activate "${ENV_PREFIX}"
_actual_prefix="$(python -c 'import sys; print(sys.prefix)')"
if [ "${_actual_prefix}" != "${ENV_PREFIX}" ]; then
  echo "conda activate did not take effect (got ${_actual_prefix})" >&2; exit 2
fi
if [ "${MODE}" = "setup" ]; then
  # faire-agent has python 3.11 + pandas; add CatBoost / scikit-learn only if missing
  python -c "import catboost, sklearn" 2>/dev/null || python -m pip install catboost scikit-learn
  python -c "import catboost, sklearn, pandas; print('catboost', catboost.__version__, 'sklearn', sklearn.__version__)"
  exit 0
fi
python -c "import catboost, sklearn" || { echo "catboost/sklearn missing in ${ENV_PREFIX}: run MODE=setup first" >&2; exit 3; }

cd "${RUN_DIR}"
python -u fish_feature_set_cv.py \
  --task-id "${SLURM_ARRAY_TASK_ID}" \
  --input "${RUN_DIR}/fish_combined_feature_sets.npz" \
  --threads "${SLURM_CPUS_PER_TASK:-16}" \
  --out-dir "${RUN_DIR}/outputs/fish_feature_set_cv"
python -c "import sys,catboost,sklearn,numpy,pandas; print('versions: python',sys.version.split()[0],'catboost',catboost.__version__,'sklearn',sklearn.__version__,'numpy',numpy.__version__,'pandas',pandas.__version__)"
