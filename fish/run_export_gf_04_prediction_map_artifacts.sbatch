#!/bin/bash
#SBATCH --job-name=gf04_map_artifacts
#SBATCH --account=191001-364393
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=gf04_prediction_map_artifacts_%j.out
#SBATCH --error=gf04_prediction_map_artifacts_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${DATASET:-gf}"
RUN_NAME="${RUN_NAME:-04_metadata_only_catboost_no_ecology}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_${DATASET}_housekeeping_grid}"
RUN_DIR="${BASE_OUT_DIR}/${RUN_NAME}"
EXPORT_DIR="${EXPORT_DIR:-model_runs/prediction_map_artifact_exports}"
EXPORT_ZIP="${EXPORT_ZIP:-gf_04_metadata_only_catboost_no_ecology_prediction_map_artifacts.zip}"
MAP_OUT_DIR="${MAP_OUT_DIR:-${BASE_OUT_DIR}/${RUN_NAME}/seasonal_prediction_maps}"
MAKE_MAP_PREDICTIONS="${MAKE_MAP_PREDICTIONS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "Dataset: ${DATASET}"
echo "Run name: ${RUN_NAME}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Run dir: ${RUN_DIR}"
echo "Export dir: ${EXPORT_DIR}"
echo "Export zip: ${EXPORT_ZIP}"
echo "Make map predictions: ${MAKE_MAP_PREDICTIONS}"
echo "Map output dir: ${MAP_OUT_DIR}"

mkdir -p "${EXPORT_DIR}"

RUN_ONLY="${RUN_NAME}" \
INCLUDE_ECOLOGY_CASES=0 \
SAVE_ARTIFACTS=1 \
OUT_DIR="${BASE_OUT_DIR}" \
bash run_catboost_granite_bins_housekeeping_grid.sbatch "${DATASET}"

if [ ! -f "${RUN_DIR}/config.json" ]; then
  echo "Missing expected config.json: ${RUN_DIR}/config.json" >&2
  exit 1
fi
model_count="$(find "${RUN_DIR}" -name '*_bin_classifier.cbm' -type f | wc -l | tr -d ' ')"
if [ "${model_count}" = "0" ]; then
  echo "No CatBoost model files found under: ${RUN_DIR}" >&2
  exit 1
fi
echo "Model files found: ${model_count}"

if [ "${MAKE_MAP_PREDICTIONS}" = "1" ]; then
  "${PYTHON_BIN}" plot_gf_04_prediction_maps.py \
    --run-dir "${RUN_DIR}" \
    --manifest-csv gf_maxn_top10_granite_manifest.csv \
    --out-dir "${MAP_OUT_DIR}"
fi

"${PYTHON_BIN}" - "${RUN_DIR}" "${EXPORT_DIR}/${EXPORT_ZIP}" \
  gf_maxn_top10_granite_manifest.csv \
  "${BASE_OUT_DIR}/catboost_granite_housekeeping_target_summary.csv" \
  "${MAP_OUT_DIR}" <<'PY'
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

run_dir = Path(sys.argv[1])
zip_path = Path(sys.argv[2])
extras = [Path(arg) for arg in sys.argv[3:]]

zip_path.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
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
