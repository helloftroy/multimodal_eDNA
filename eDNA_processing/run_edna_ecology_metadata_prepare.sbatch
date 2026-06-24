#!/bin/bash
#SBATCH --job-name=edna_ecology_meta_prep
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=edna_ecology_metadata_prepare_%j.out
#SBATCH --error=edna_ecology_metadata_prepare_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

ASSAY="${ASSAY:-16s}"
TRANSFORM="${TRANSFORM:-hellinger}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
EDNA_SCORES="${EDNA_SCORES:-}"
OUT_CSV="${OUT_CSV:-edna_ecology_metadata_${ASSAY}_${TRANSFORM}_manifest.csv}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Assay/transform: ${ASSAY}/${TRANSFORM}"
echo "eDNA scores: ${EDNA_SCORES:-auto}"
echo "Output CSV: ${OUT_CSV}"

SCORE_ARGS=()
if [ -n "${EDNA_SCORES}" ]; then
  SCORE_ARGS=(--edna-scores "${EDNA_SCORES}")
fi

"${PYTHON_BIN}" make_edna_ecology_metadata_manifest.py \
  --assay "${ASSAY}" \
  --transform "${TRANSFORM}" \
  "${SCORE_ARGS[@]}" \
  --out-csv "${OUT_CSV}"

echo "Job finished: $(date)"
