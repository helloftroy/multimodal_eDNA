#!/bin/bash
#SBATCH --job-name=edna_phys_granite_embed
#SBATCH --account=191001-364393
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=extract_granite_edna_physchem_embeddings_%j.out
#SBATCH --error=extract_granite_edna_physchem_embeddings_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
MANIFEST_CSV="${MANIFEST_CSV:-edna_granite_physchem_manifest.csv}"
OUT_DIR="${OUT_DIR:-model_runs/granite_edna_physchem_embedding_exports}"
BUNDLE_NAME="${BUNDLE_NAME:-edna_physchem_granite_embeddings_bundle.zip}"
SAMPLE_SIZE="${SAMPLE_SIZE:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MAX_PCS="${MAX_PCS:-50}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
export HF_HOME="${HF_HOME:-../hf_cache}"
CURRENT_REPO_ROOT="$(cd .. && pwd)"
LOCAL_REPO_ROOT="${LOCAL_REPO_ROOT:-/Users/hellpark/multimodal_seusmbol/multimodal_granite}"
REPLACE_PATH_PREFIX="${REPLACE_PATH_PREFIX:-${LOCAL_REPO_ROOT}=${CURRENT_REPO_ROOT}}"
TILE_SEARCH_DIRS="${TILE_SEARCH_DIRS:-${TILES_DIRS:-}}"

TARGET_COLUMNS=(
  phys_temp
  phys_sal
  phys_o2_ctd
  phys_nh4
  phys_po4
  phys_no3_no2
  phys_no3
  phys_no2
  phys_si
  phys_chl
  phys_pheo
)

EXTRA_METADATA_COLUMNS=(
  edna_event_id
  edna_time
  edna_lat
  edna_lon
  group_id
  keyfield
  materialSampleID
  cruise_id
  expedition_id
  line_id
  line_name
  station
  depth_category
  minimumDepthInMeters
  maximumDepthInMeters
  tot_depth_water_col
  replicate_count
  physiochem_matched
  phys_temp
  phys_sal
  phys_o2_ctd
  phys_nh4
  phys_po4
  phys_no3_no2
  phys_no3
  phys_no2
  phys_si
  phys_chl
  phys_pheo
)

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Output dir: ${OUT_DIR}"
echo "Bundle name: ${BUNDLE_NAME}"
echo "Sample size: ${SAMPLE_SIZE}"
echo "Batch size: ${BATCH_SIZE}"
echo "Max PCs: ${MAX_PCS}"
echo "Require tiles: ${REQUIRE_TILES}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "Replace path prefix: ${REPLACE_PATH_PREFIX:-none}"
echo "Extra tile search dirs: ${TILE_SEARCH_DIRS:-none}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi

PATH_ARGS=()
if [ "${REQUIRE_TILES}" = "1" ]; then
  PATH_ARGS=(--require-tiles)
fi

REPLACE_ARGS=()
if [ -n "${REPLACE_PATH_PREFIX}" ]; then
  REPLACE_ARGS=(--replace-path-prefix "${REPLACE_PATH_PREFIX}")
fi

TILE_SEARCH_ARGS=()
if [ -n "${TILE_SEARCH_DIRS}" ]; then
  IFS=':' read -r -a TILE_SEARCH_ARRAY <<< "${TILE_SEARCH_DIRS}"
  for tile_dir in "${TILE_SEARCH_ARRAY[@]}"; do
    TILE_SEARCH_ARGS+=(--tile-search-dir "${tile_dir}")
  done
fi

"${PYTHON_BIN}" ../fish/extract_granite_fish_embeddings.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${OUT_DIR}" \
  --bundle-name "${BUNDLE_NAME}" \
  --model-name "${MODEL_NAME}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  "${REPLACE_ARGS[@]}" \
  "${TILE_SEARCH_ARGS[@]}" \
  --target-columns "${TARGET_COLUMNS[@]}" \
  --extra-metadata-columns "${EXTRA_METADATA_COLUMNS[@]}" \
  --sample-size "${SAMPLE_SIZE}" \
  --batch-size "${BATCH_SIZE}" \
  --max-pcs "${MAX_PCS}" \
  --nan-fill-value "${NAN_FILL_VALUE}"

echo "Bundle ready: ${OUT_DIR}/${BUNDLE_NAME}"
echo "Job finished: $(date)"
