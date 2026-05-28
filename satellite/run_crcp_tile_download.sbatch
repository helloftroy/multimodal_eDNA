#!/bin/bash
#SBATCH --job-name=crcp_tiles
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/crcp_tiles_%j.out
#SBATCH --error=logs/crcp_tiles_%j.err

set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs

# If your cluster requires modules/conda, uncomment and edit these lines:
# module load anaconda
# conda activate granite_sat

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(command -v python3)"
python3 --version

# Defaults can be overridden at submit time:
#   sbatch --export=ALL,BATCH_SIZE=2,MAX_BATCHES=10 run_crcp_tile_download.sbatch
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MIN_VALID="${MIN_VALID:-0.8}"
export RUN_SEARCH="${RUN_SEARCH:-0}"
export START_OLCI="${START_OLCI:-0}"
export MAX_BATCHES="${MAX_BATCHES:-0}"

./run_crcp_tile_download.sh

echo "Running tile QA..."
python3 check_tiles.py

echo "Job finished: $(date)"
