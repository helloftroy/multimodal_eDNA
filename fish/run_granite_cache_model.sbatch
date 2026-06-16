#!/bin/bash
#SBATCH --job-name=granite_cache
#SBATCH --partition=service
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=granite_cache_model_%j.out
#SBATCH --error=granite_cache_model_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
export MODEL_NAME
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Model: ${MODEL_NAME}"
echo "HF_HOME: ${HF_HOME}"

"${PYTHON_BIN}" - <<'PY'
import os
from huggingface_hub import snapshot_download

model_name = os.environ.get("MODEL_NAME", "ibm-granite/granite-geospatial-ocean")
snapshot_dir = snapshot_download(model_name)
print(f"Cached {model_name} at: {snapshot_dir}")
PY

echo "Job finished: $(date)"
