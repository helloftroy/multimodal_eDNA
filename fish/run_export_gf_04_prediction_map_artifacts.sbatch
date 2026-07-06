#!/bin/bash
#SBATCH --job-name=fish_map_artifacts
#SBATCH --account=191001-364393
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=fish_prediction_map_artifacts_%j.out
#SBATCH --error=fish_prediction_map_artifacts_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
RUN_NAMES="${RUN_NAMES:-01_satellite_only_no_ecology 03_metadata_only_granite_no_ecology 04_metadata_only_catboost_no_ecology 05_satellite_plus_catboost_metadata_no_ecology}"
MAP_RUN_NAME="${MAP_RUN_NAME:-04_metadata_only_catboost_no_ecology}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_${DATASET}_housekeeping_grid}"
MAP_RUN_DIR="${BASE_OUT_DIR}/${MAP_RUN_NAME}"
EXPORT_DIR="${EXPORT_DIR:-model_runs/prediction_map_artifact_exports}"
EXPORT_ZIP="${EXPORT_ZIP:-${DATASET}_no_ecology_prediction_map_artifacts.zip}"
MAP_OUT_DIR="${MAP_OUT_DIR:-${BASE_OUT_DIR}/${MAP_RUN_NAME}/seasonal_prediction_maps}"
MAKE_MAP_PREDICTIONS="${MAKE_MAP_PREDICTIONS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "${DATASET}" in
  gf|gf_maxn)
    MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-}"
    ;;
  combined|all)
    MANIFEST_CSV="${MANIFEST_CSV:-combined_top10_granite_manifest.csv}"
    TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
    ;;
  fwc|fwc_fim)
    MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-}"
    ;;
  crcp|crcp_long)
    MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE:-}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp, combined." >&2
    exit 2
    ;;
esac

echo "Dataset: ${DATASET}"
echo "Run names: ${RUN_NAMES}"
echo "Map run name: ${MAP_RUN_NAME}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Map run dir: ${MAP_RUN_DIR}"
echo "Manifest CSV: ${MANIFEST_CSV}"
echo "Target columns file: ${TARGET_COLUMNS_FILE:-auto}"
echo "Export dir: ${EXPORT_DIR}"
echo "Export zip: ${EXPORT_ZIP}"
echo "Make map predictions: ${MAKE_MAP_PREDICTIONS}"
echo "Map output dir: ${MAP_OUT_DIR}"

mkdir -p "${EXPORT_DIR}"

RUN_ONLY="${RUN_NAMES}" \
INCLUDE_ECOLOGY_CASES=0 \
SAVE_ARTIFACTS=1 \
OUT_DIR="${BASE_OUT_DIR}" \
PLAIN_MANIFEST="${MANIFEST_CSV}" \
TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE}" \
bash run_catboost_granite_bins_housekeeping_grid.sbatch "${DATASET}"

for run_name in ${RUN_NAMES}; do
  run_dir="${BASE_OUT_DIR}/${run_name}"
  if [ ! -f "${run_dir}/config.json" ]; then
    echo "Missing expected config.json: ${run_dir}/config.json" >&2
    exit 1
  fi
  model_count="$(find "${run_dir}" -name '*_bin_classifier.cbm' -type f | wc -l | tr -d ' ')"
  if [ "${model_count}" = "0" ]; then
    echo "No CatBoost model files found under: ${run_dir}" >&2
    exit 1
  fi
  echo "${run_name}: model files found: ${model_count}"
done

if [ "${MAKE_MAP_PREDICTIONS}" = "1" ]; then
  "${PYTHON_BIN}" plot_gf_04_prediction_maps.py \
    --run-dir "${MAP_RUN_DIR}" \
    --manifest-csv "${MANIFEST_CSV}" \
    --out-dir "${MAP_OUT_DIR}"
fi

"${PYTHON_BIN}" - "${BASE_OUT_DIR}" "${RUN_NAMES}" "${MAP_RUN_NAME}" "${EXPORT_DIR}/${EXPORT_ZIP}" \
  "${MANIFEST_CSV}" \
  "${TARGET_COLUMNS_FILE}" \
  "${BASE_OUT_DIR}/catboost_granite_housekeeping_target_summary.csv" \
  "${BASE_OUT_DIR}/catboost_granite_housekeeping_summary.csv" \
  "${BASE_OUT_DIR}/run_index.csv" \
  "${MAP_OUT_DIR}" <<'PY'
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

base_out_dir = Path(sys.argv[1])
run_names = sys.argv[2].split()
map_run_name = sys.argv[3]
zip_path = Path(sys.argv[4])
extras = [Path(arg) for arg in sys.argv[5:] if arg]

zip_path.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for run_name in run_names:
        run_dir = base_out_dir / run_name
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                zf.write(path, Path("runs") / run_name / path.relative_to(run_dir))
                if run_name == map_run_name:
                    zf.write(path, Path("run") / path.relative_to(run_dir))
    for extra in extras:
        if extra.exists() and extra.is_file():
            zf.write(extra, Path("inputs") / extra.name)
        elif extra.exists() and extra.is_dir():
            for path in sorted(extra.rglob("*")):
                if path.is_file():
                    zf.write(path, Path("maps") / path.relative_to(extra))

print(f"Wrote export zip: {zip_path}")
PY

echo "Bundle ready: ${EXPORT_DIR}/${EXPORT_ZIP}"
echo "Job finished: $(date)"
