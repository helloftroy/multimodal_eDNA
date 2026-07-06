#!/bin/bash
#SBATCH --job-name=cb_granite_grid
#SBATCH --account=191001-364393
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=catboost_granite_bins_housekeeping_grid_%j.out
#SBATCH --error=catboost_granite_bins_housekeeping_grid_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_${DATASET}_housekeeping_grid}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT:-}"
CHECKPOINT_TAG="${CHECKPOINT_TAG:-}"
if [ -n "${BACKBONE_CHECKPOINT}" ] && [ -z "${CHECKPOINT_TAG}" ]; then
  checkpoint_base="$(basename "${BACKBONE_CHECKPOINT}")"
  CHECKPOINT_TAG="${checkpoint_base%.pt}"
  CHECKPOINT_TAG="${CHECKPOINT_TAG//[^A-Za-z0-9_.-]/_}"
fi
case "${DATASET}" in
  combined|all)
    PLAIN_MANIFEST="${PLAIN_MANIFEST:-combined_top10_granite_manifest.csv}"
    ECOLOGY_MANIFEST="${ECOLOGY_MANIFEST:-combined_top10_granite_manifest_ecology.csv}"
    TARGET_COLUMNS_FILE_DEFAULT="${TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
    ECOLOGY_SELECTION_CSV_DEFAULT="${ECOLOGY_SELECTION_CSV:-combined_top10_granite_manifest_ecology.ecology_feature_selection.csv}"
    ;;
  *)
    PLAIN_MANIFEST="${PLAIN_MANIFEST:-gf_maxn_top10_granite_manifest.csv}"
    ECOLOGY_MANIFEST="${ECOLOGY_MANIFEST:-gf_maxn_top10_granite_manifest_ecology.csv}"
    TARGET_COLUMNS_FILE_DEFAULT="${TARGET_COLUMNS_FILE:-}"
    ECOLOGY_SELECTION_CSV_DEFAULT="${ECOLOGY_SELECTION_CSV:-gf_maxn_top10_granite_manifest_ecology.ecology_feature_selection.csv}"
    ;;
esac
SEED="${SEED:-7}"
RUN_ONLY="${RUN_ONLY:-}"
INCLUDE_ECOLOGY_CASES="${INCLUDE_ECOLOGY_CASES:-auto}"
if [ -n "${CHECKPOINT_TAG}" ]; then
  EMBEDDING_CACHE_DIR="${EMBEDDING_CACHE_DIR:-${BASE_OUT_DIR}/embedding_cache_${CHECKPOINT_TAG}}"
else
  EMBEDDING_CACHE_DIR="${EMBEDDING_CACHE_DIR:-${BASE_OUT_DIR}/embedding_cache}"
fi
PLAIN_EMBEDDINGS_NPY="${PLAIN_EMBEDDINGS_NPY:-${EMBEDDING_CACHE_DIR}/plain_manifest_granite_pooled_embeddings.npy}"
ECOLOGY_EMBEDDINGS_NPY="${ECOLOGY_EMBEDDINGS_NPY:-${EMBEDDING_CACHE_DIR}/ecology_manifest_granite_pooled_embeddings.npy}"

if [ "${INCLUDE_ECOLOGY_CASES}" = "auto" ]; then
  if [ -f "${ECOLOGY_MANIFEST}" ]; then
    INCLUDE_ECOLOGY_CASES="1"
  else
    INCLUDE_ECOLOGY_CASES="0"
    echo "Ecology manifest not found; running no-ecology cases only: ${ECOLOGY_MANIFEST}"
  fi
fi

mkdir -p "${BASE_OUT_DIR}/logs" "${EMBEDDING_CACHE_DIR}"
RUN_INDEX="${BASE_OUT_DIR}/run_index.csv"
echo "run_name,feature_mode,metadata_preset,include_ecology,manifest_csv,out_dir,log_path" > "${RUN_INDEX}"
echo "Backbone checkpoint: ${BACKBONE_CHECKPOINT:-base Granite}"
echo "Checkpoint tag: ${CHECKPOINT_TAG:-base}"
echo "Embedding cache dir: ${EMBEDDING_CACHE_DIR}"
echo "Run only: ${RUN_ONLY:-all cases}"

should_run_case() {
  local run_name="$1"
  if [ -z "${RUN_ONLY}" ]; then
    return 0
  fi
  local requested
  for requested in ${RUN_ONLY}; do
    if [ "${requested}" = "${run_name}" ]; then
      return 0
    fi
  done
  return 1
}

run_only_needs_embeddings() {
  if [ -z "${RUN_ONLY}" ]; then
    return 0
  fi
  local requested
  for requested in ${RUN_ONLY}; do
    case "${requested}" in
      *satellite*)
        return 0
        ;;
    esac
  done
  return 1
}

prepare_embeddings() {
  local label="$1"
  local manifest_csv="$2"
  local embeddings_npy="$3"
  local prep_out_dir="${BASE_OUT_DIR}/embedding_cache/${label}_prepare"
  local prep_log="${BASE_OUT_DIR}/logs/prepare_embeddings_${label}.log"

  if [ -s "${embeddings_npy}" ]; then
    echo "Reusing cached ${label} embeddings: ${embeddings_npy}"
    return
  fi

  echo ""
  echo "######## CATBOOST_GRANITE_PREPARE_EMBEDDINGS_BEGIN ${label} ########"
  echo "manifest_csv=${manifest_csv}"
  echo "embeddings_npy=${embeddings_npy}"
  echo "prep_out_dir=${prep_out_dir}"

  FEATURE_MODE="satellite" \
  METADATA_PRESET="none" \
  METADATA_FEATURES="" \
  MANIFEST_CSV="${manifest_csv}" \
  INCLUDE_ECOLOGY_FEATURES="0" \
  ECOLOGY_FEATURES="" \
  ECOLOGY_SELECTION_CSV="" \
  OUT_DIR="${prep_out_dir}" \
  TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE_DEFAULT}" \
  SEED="${SEED}" \
  SAVE_ARTIFACTS="0" \
  SAVE_EMBEDDINGS_NPY="${embeddings_npy}" \
  PREPARE_EMBEDDINGS_ONLY="1" \
  BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT}" \
  bash run_catboost_granite_bins.sbatch "${DATASET}" 2>&1 | tee "${prep_log}"

  if [ ! -s "${embeddings_npy}" ]; then
    echo "Expected embedding cache was not created: ${embeddings_npy}" >&2
    exit 1
  fi
  echo "######## CATBOOST_GRANITE_PREPARE_EMBEDDINGS_END ${label} ########"
}

run_case() {
  local run_name="$1"
  local feature_mode="$2"
  local metadata_preset="$3"
  local include_ecology="$4"
  local manifest_csv="$5"

  local out_dir="${BASE_OUT_DIR}/${run_name}"
  local log_path="${BASE_OUT_DIR}/logs/${run_name}.log"
  local ecology_selection_csv=""
  local embeddings_npy=""
  if [ "${include_ecology}" = "1" ]; then
    ecology_selection_csv="${ECOLOGY_SELECTION_CSV_DEFAULT}"
  fi
  if [ "${feature_mode}" = "satellite" ] || [ "${feature_mode}" = "all" ]; then
    if [ "${manifest_csv}" = "${ECOLOGY_MANIFEST}" ]; then
      embeddings_npy="${ECOLOGY_EMBEDDINGS_NPY}"
    else
      embeddings_npy="${PLAIN_EMBEDDINGS_NPY}"
    fi
  fi

  if ! should_run_case "${run_name}"; then
    echo "Skipping ${run_name}; RUN_ONLY=${RUN_ONLY}"
    return
  fi

  echo ""
  echo "######## CATBOOST_GRANITE_GRID_BEGIN ${run_name} ########"
  echo "feature_mode=${feature_mode}"
  echo "metadata_preset=${metadata_preset}"
  echo "include_ecology=${include_ecology}"
  echo "manifest_csv=${manifest_csv}"
  echo "embeddings_npy=${embeddings_npy:-none}"
  echo "out_dir=${out_dir}"
  echo "log_path=${log_path}"

  FEATURE_MODE="${feature_mode}" \
  METADATA_PRESET="${metadata_preset}" \
  METADATA_FEATURES="" \
  MANIFEST_CSV="${manifest_csv}" \
  INCLUDE_ECOLOGY_FEATURES="${include_ecology}" \
  ECOLOGY_FEATURES="" \
  ECOLOGY_SELECTION_CSV="${ecology_selection_csv}" \
  OUT_DIR="${out_dir}" \
  TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE_DEFAULT}" \
  SEED="${SEED}" \
  SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}" \
  EMBEDDINGS_NPY="${embeddings_npy}" \
  BACKBONE_CHECKPOINT="${BACKBONE_CHECKPOINT}" \
  bash run_catboost_granite_bins.sbatch "${DATASET}" 2>&1 | tee "${log_path}"

  echo "${run_name},${feature_mode},${metadata_preset},${include_ecology},${manifest_csv},${out_dir},${log_path}" >> "${RUN_INDEX}"
  echo "######## CATBOOST_GRANITE_GRID_END ${run_name} ########"
}

if run_only_needs_embeddings; then
  prepare_embeddings "plain" "${PLAIN_MANIFEST}" "${PLAIN_EMBEDDINGS_NPY}"
elif [ -n "${RUN_ONLY}" ]; then
  echo "Skipping embedding preparation because RUN_ONLY contains no satellite/all cases."
fi
if [ "${INCLUDE_ECOLOGY_CASES}" = "1" ] && run_only_needs_embeddings; then
  prepare_embeddings "ecology" "${ECOLOGY_MANIFEST}" "${ECOLOGY_EMBEDDINGS_NPY}"
fi

run_case "01_satellite_only_no_ecology" "satellite" "none" "0" "${PLAIN_MANIFEST}"
run_case "03_metadata_only_granite_no_ecology" "metadata" "granite" "0" "${PLAIN_MANIFEST}"
run_case "04_metadata_only_catboost_no_ecology" "metadata" "catboost" "0" "${PLAIN_MANIFEST}"
run_case "05_satellite_plus_catboost_metadata_no_ecology" "all" "catboost" "0" "${PLAIN_MANIFEST}"
if [ "${INCLUDE_ECOLOGY_CASES}" = "1" ]; then
  run_case "02_satellite_plus_ecology_no_metadata" "satellite" "none" "1" "${ECOLOGY_MANIFEST}"
  run_case "06_metadata_only_catboost_plus_ecology" "metadata" "catboost" "1" "${ECOLOGY_MANIFEST}"
  run_case "07_satellite_plus_catboost_metadata_plus_ecology" "all" "catboost" "1" "${ECOLOGY_MANIFEST}"
  run_case "08_ecology_only" "metadata" "none" "1" "${ECOLOGY_MANIFEST}"
else
  echo "Skipped ecology cases because INCLUDE_ECOLOGY_CASES=${INCLUDE_ECOLOGY_CASES}."
fi

"${PYTHON_BIN}" - "${RUN_INDEX}" "${BASE_OUT_DIR}/catboost_granite_housekeeping_summary.csv" "${BASE_OUT_DIR}/catboost_granite_housekeeping_target_summary.csv" <<'PY'
import csv
import math
import sys
from pathlib import Path

run_index = Path(sys.argv[1])
out_csv = Path(sys.argv[2])
target_out_csv = Path(sys.argv[3])
metric_columns = [
    "val_presence_prevalence",
    "val_presence_auroc",
    "val_presence_auprc",
    "val_hotspot_prevalence_present_only",
    "val_hotspot_auprc_present_only",
    "val_bin_accuracy",
    "test_presence_prevalence",
    "test_presence_auroc",
    "test_presence_auprc",
    "test_hotspot_prevalence_present_only",
    "test_hotspot_auprc_present_only",
    "test_bin_accuracy",
]

def parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan

def mean(values):
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else math.nan

def format_float(value):
    return "nan" if not math.isfinite(value) else f"{value:.4f}"

def read_summary_rows(log_path):
    lines = Path(log_path).read_text(errors="replace").splitlines()
    rows = []
    for idx, line in enumerate(lines):
        if line.strip() != "=== CatBoost Granite Bin Summary ===":
            continue
        if idx + 1 >= len(lines):
            continue
        header = next(csv.reader([lines[idx + 1]]))
        for row_line in lines[idx + 2:]:
            if not row_line.strip() or row_line.startswith("Job finished:"):
                break
            if row_line.startswith("{") or row_line.startswith("==="):
                break
            try:
                values = next(csv.reader([row_line]))
            except csv.Error:
                continue
            if len(values) != len(header):
                continue
            rows.append(dict(zip(header, values)))
    return rows

summary_rows = []
target_summary_rows = []
with run_index.open(newline="") as f:
    for run in csv.DictReader(f):
        target_rows = read_summary_rows(run["log_path"])
        for target_row in target_rows:
            target_summary_rows.append({**run, **target_row})
        out = dict(run)
        out["targets"] = str(len({row.get("target", "") for row in target_rows if row.get("target", "")}))
        for col in metric_columns:
            out[f"mean_{col}"] = format_float(mean(parse_float(row.get(col)) for row in target_rows))
        summary_rows.append(out)

fieldnames = [
    "run_name",
    "feature_mode",
    "metadata_preset",
    "include_ecology",
    "manifest_csv",
    "out_dir",
    "targets",
    *[f"mean_{col}" for col in metric_columns],
    "log_path",
]
with out_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(summary_rows)

target_fieldnames = [
    "run_name",
    "feature_mode",
    "metadata_preset",
    "include_ecology",
    "manifest_csv",
    "out_dir",
    "target",
    "available_n",
    *metric_columns,
    "log_path",
]
with target_out_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=target_fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(target_summary_rows)

print("")
print("=== CatBoost Granite Housekeeping Grid Summary ===")
with out_csv.open() as f:
    print(f.read().strip())
print(f"Wrote summary: {out_csv}")
print(f"Wrote target summary: {target_out_csv}")
PY

echo "Job finished: $(date)"
