#!/bin/bash
#SBATCH --job-name=crcp_tiles
#SBATCH --partition=service
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/crcp_tiles_%j.out
#SBATCH --error=logs/crcp_tiles_%j.err

set -euo pipefail

# If your cluster requires modules/conda, uncomment and edit these lines:
# module load anaconda
# conda activate granite_sat

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python: $(command -v python3)"
python3 --version

if [ -f cdse_credentials.sh ]; then
  # Local, gitignored file with CDSE_USERNAME/CDSE_PASSWORD exports.
  # Create it once on HPC from cdse_credentials.sh.example.
  source cdse_credentials.sh
fi

: "${CDSE_USERNAME:?Set CDSE_USERNAME before submitting this job.}"
: "${CDSE_PASSWORD:?Set CDSE_PASSWORD before submitting this job.}"
export CDSE_USERNAME
export CDSE_PASSWORD
export CDSE_SSL_NO_VERIFY="${CDSE_SSL_NO_VERIFY:-0}"
export CDSE_TOKEN_TIMEOUT="${CDSE_TOKEN_TIMEOUT:-600}"
export CDSE_CONNECT_TIMEOUT="${CDSE_CONNECT_TIMEOUT:-300}"
export CDSE_TOKEN_METHOD="${CDSE_TOKEN_METHOD:-curl}"

# Defaults can be overridden at submit time:
#   sbatch --export=ALL,BATCH_SIZE=2,MAX_BATCHES=10 run_crcp_tile_download.sbatch
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MIN_VALID="${MIN_VALID:-0.8}"
export RUN_SEARCH="${RUN_SEARCH:-0}"
export START_OLCI="${START_OLCI:-0}"
export STOP_OLCI="${STOP_OLCI:-0}"
export MAX_BATCHES="${MAX_BATCHES:-0}"
export DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-6}"
export DOWNLOAD_TIMEOUT="${DOWNLOAD_TIMEOUT:-1800}"
export RETRY_SLEEP="${RETRY_SLEEP:-30}"
export SEARCH_RETRIES="${SEARCH_RETRIES:-12}"
export SEARCH_TIMEOUT="${SEARCH_TIMEOUT:-180}"
export SEARCH_RETRY_BASE_SLEEP="${SEARCH_RETRY_BASE_SLEEP:-60}"

./run_crcp_tile_download.sh

echo "Running tile QA..."
python3 check_tiles.py

echo "Job finished: $(date)"
