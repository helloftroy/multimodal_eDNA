#!/bin/bash
# Fish spatial-block sensitivity + cross-fitted residual heads (CPU, CatBoost).
#   setup (once, internet):  sbatch --account=191001-364393 --partition=service --export=ALL,MODE=setup fish_sensitivity.sbatch
#   run:                     sbatch --account=191001-364393 --export=ALL,MODE=run fish_sensitivity.sbatch
#SBATCH --job-name=fish_block_sens
#SBATCH --partition=morrill
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=fish_block_sens_%j.out

set -euo pipefail
SCRATCH_ROOT=/scratch/morrill/users/hmp278
# $WORK is predefined on Morrill (/work/morrill), so use our own name; default = folder sbatch was run from
RUN_DIR="${RUN_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
ENV_PREFIX="${SCRATCH_ROOT}/conda_envs/granite-sens"
export PIP_CACHE_DIR="${SCRATCH_ROOT}/conda_envs/pip_cache"
export CONDA_PKGS_DIRS="${SCRATCH_ROOT}/conda_envs/conda_pkgs"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/xdg_cache"
export MPLCONFIGDIR="${SCRATCH_ROOT}/mpl_cache"
source "${SCRATCH_ROOT}/miniforge3/etc/profile.d/conda.sh"

MODE="${MODE:-run}"
if [ "${MODE}" = "setup" ]; then
  if [ ! -d "${ENV_PREFIX}" ]; then
    conda create -y -p "${ENV_PREFIX}" -c conda-forge python=3.11 numpy pandas scipy scikit-learn catboost
  fi
  conda activate "${ENV_PREFIX}"
  python -c "import catboost, sklearn, pandas; print('catboost', catboost.__version__, 'sklearn', sklearn.__version__)"
  exit 0
fi

conda activate "${ENV_PREFIX}"
_actual_prefix="$(python -c 'import sys; print(sys.prefix)')"
if [ "${_actual_prefix}" != "${ENV_PREFIX}" ]; then
  echo "conda activate did not take effect (got ${_actual_prefix})" >&2; exit 2
fi

cd "${RUN_DIR}"
python -u spatial_block_sensitivity.py \
  --part fish \
  --fish-manifest "${RUN_DIR}/gf_maxn_top10_granite_manifest.csv" \
  --fish-bundle "${RUN_DIR}/gf_granite_fish_embeddings_bundle.zip" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" \
  --out-dir "${RUN_DIR}/outputs"
python -u bootstrap_oof.py --part fish --out-dir "${RUN_DIR}/outputs" \
  --fish-manifest "${RUN_DIR}/gf_maxn_top10_granite_manifest.csv"
python -c "import sys,catboost,sklearn,numpy,pandas,scipy; print('versions: python',sys.version.split()[0],'catboost',catboost.__version__,'sklearn',sklearn.__version__,'numpy',numpy.__version__,'pandas',pandas.__version__)"
ls -la "${RUN_DIR}/outputs"
