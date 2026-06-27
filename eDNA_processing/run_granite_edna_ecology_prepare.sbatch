#!/bin/bash
#SBATCH --job-name=edna_granite_manifest
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=edna_granite_ecology_prepare_%j.out
#SBATCH --error=edna_granite_ecology_prepare_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

ASSAY="${ASSAY:-16s}"
TRANSFORM="${TRANSFORM:-hellinger}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_DAYS="${MAX_DAYS:-3}"
MAX_KM="${MAX_KM:-20}"
TILE_PROGRESS_EVERY="${TILE_PROGRESS_EVERY:-100000}"
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-3}}"
TILE_INDEX_CSV="${TILE_INDEX_CSV:-edna_granite_tile_index_${ASSAY}_${TRANSFORM}_maxdays${MAX_DAYS}.csv}"
OUT_CSV="${OUT_CSV:-edna_granite_ecology_${ASSAY}_${TRANSFORM}_manifest.csv}"
EDNA_SCORES="${EDNA_SCORES:-}"
EXTRA_SCORES="${EXTRA_SCORES:-}"
LOCAL_NMF_METADATA="${ASSAY}_replicate_averaged_metadata.csv"
FALLBACK_NMF_METADATA="../eDNA_data_sources/processed/hellinger_nmf_exports/${ASSAY}_replicate_averaged_metadata.csv"

TILES_DIRS_DEFAULT=("../satellite/granite_data/tiles" "../satellite/granite_data/tiles 2" "../satellite/granite_data/tiles 3" "../satellite/granite_data/tiles 4")
TILES_DIRS_TEXT="${TILES_DIRS:-}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Assay/transform: ${ASSAY}/${TRANSFORM}"
echo "Output manifest: ${OUT_CSV}"
if [ -z "${EDNA_SCORES}" ]; then
  if [ -f "${LOCAL_NMF_METADATA}" ]; then
    EDNA_SCORES="${LOCAL_NMF_METADATA}"
  elif [ -f "${FALLBACK_NMF_METADATA}" ]; then
    EDNA_SCORES="${FALLBACK_NMF_METADATA}"
  fi
fi
echo "eDNA scores/metadata input: ${EDNA_SCORES:-auto PCA default}"
echo "Extra score tables: ${EXTRA_SCORES:-none}"
echo "Max days: ${MAX_DAYS}"
echo "Max km: ${MAX_KM}"
echo "Tile index CSV: ${TILE_INDEX_CSV}"
echo "Tile metadata workers: ${NUM_WORKERS}"

SCORE_ARGS=()
if [ -n "${EDNA_SCORES}" ]; then
  SCORE_ARGS=(--edna-scores "${EDNA_SCORES}")
fi
if [ -n "${EXTRA_SCORES}" ]; then
  read -r -a EXTRA_SCORES_ARRAY <<< "${EXTRA_SCORES}"
  for extra_score in "${EXTRA_SCORES_ARRAY[@]}"; do
    SCORE_ARGS+=(--extra-scores "${extra_score}")
  done
fi

TILE_ARGS=()
if [ -n "${TILES_DIRS_TEXT}" ]; then
  read -r -a TILES_DIRS_ARRAY <<< "${TILES_DIRS_TEXT}"
else
  TILES_DIRS_ARRAY=("${TILES_DIRS_DEFAULT[@]}")
fi
for tile_dir in "${TILES_DIRS_ARRAY[@]}"; do
  if [ -d "${tile_dir}" ]; then
    TILE_ARGS+=(--tiles-dir "${tile_dir}")
  fi
done

"${PYTHON_BIN}" make_edna_granite_manifest.py \
  --assay "${ASSAY}" \
  --transform "${TRANSFORM}" \
  "${SCORE_ARGS[@]}" \
  "${TILE_ARGS[@]}" \
  --out-csv "${OUT_CSV}" \
  --max-days "${MAX_DAYS}" \
  --max-km "${MAX_KM}" \
  --tile-progress-every "${TILE_PROGRESS_EVERY}" \
  --tile-index-csv "${TILE_INDEX_CSV}" \
  --num-workers "${NUM_WORKERS}"

echo "Job finished: $(date)"
