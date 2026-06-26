#!/bin/bash
#SBATCH --job-name=cb_edna_nmf_screen
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=catboost_granite_edna_nmf_screen_%j.out
#SBATCH --error=catboost_granite_edna_nmf_screen_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
ASSAYS="${ASSAYS:-16s 18s}"
K_VALUES="${K_VALUES:-5 10 15 20}"
FEATURE_MODES="${FEATURE_MODES:-satellite metadata all}"
TRANSFORM="${TRANSFORM:-hellinger}"
METADATA_PRESET="${METADATA_PRESET:-basis256}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_edna_nmf_screen}"
EMBEDDING_CACHE_DIR="${EMBEDDING_CACHE_DIR:-${BASE_OUT_DIR}/embedding_cache}"
EMBEDDING_BATCH_SIZE="${EMBEDDING_BATCH_SIZE:-16}"
ITERATIONS="${ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-50}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
SEED="${SEED:-7}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
REQUIRE_TILES="${REQUIRE_TILES:-1}"
SAVE_MODELS="${SAVE_MODELS:-0}"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-0}"
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Assays: ${ASSAYS}"
echo "K values: ${K_VALUES}"
echo "Feature modes: ${FEATURE_MODES}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Embedding cache dir: ${EMBEDDING_CACHE_DIR}"
echo "Metadata preset: ${METADATA_PRESET}"
echo "HF_HOME: ${HF_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

mkdir -p "${BASE_OUT_DIR}/logs" "${EMBEDDING_CACHE_DIR}"
RUN_INDEX="${BASE_OUT_DIR}/run_index.csv"
echo "assay,k,feature_mode,manifest_csv,extra_scores,embeddings_npy,out_dir,summary_csv,log_path,status" > "${RUN_INDEX}"

LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
fi
TILE_ARGS=()
if [ "${REQUIRE_TILES}" = "1" ]; then
  TILE_ARGS=(--require-tiles)
fi
SAVE_ARGS=()
if [ "${SAVE_MODELS}" = "1" ]; then
  SAVE_ARGS+=(--save-models)
fi
if [ "${SAVE_PREDICTIONS}" = "1" ]; then
  SAVE_ARGS+=(--save-predictions)
fi

target_columns_for_k() {
  local k="$1"
  local cols=()
  local i
  for i in $(seq 1 "${k}"); do
    cols+=("NMF${i}")
  done
  echo "${cols[*]}"
}

prepare_embeddings() {
  local assay="$1"
  local manifest_csv="$2"
  local embeddings_npy="$3"
  local prep_dir="${BASE_OUT_DIR}/prepare_embeddings_${assay}"
  local prep_log="${BASE_OUT_DIR}/logs/prepare_embeddings_${assay}.log"

  if [ -s "${embeddings_npy}" ]; then
    echo "Reusing cached ${assay} embeddings: ${embeddings_npy}"
    return
  fi
  if [ ! -f "${manifest_csv}" ]; then
    echo "Cannot prepare ${assay} embeddings; missing manifest: ${manifest_csv}" >&2
    return 1
  fi

  echo ""
  echo "######## EDNA_NMF_PREPARE_EMBEDDINGS_BEGIN ${assay} ########"
  FEATURE_MODE="satellite"
  "${PYTHON_BIN}" train_catboost_granite_edna_ecology.py \
    --manifest-csv "${manifest_csv}" \
    --out-dir "${prep_dir}" \
    --model-name "${MODEL_NAME}" \
    "${LOCAL_FILE_ARGS[@]}" \
    "${TILE_ARGS[@]}" \
    --feature-mode satellite \
    --metadata-preset "${METADATA_PRESET}" \
    --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
    --save-embeddings-npy "${embeddings_npy}" \
    --prepare-embeddings-only \
    --iterations "${ITERATIONS}" \
    --learning-rate "${LEARNING_RATE}" \
    --depth "${DEPTH}" \
    --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
    --verbose-every "${VERBOSE_EVERY}" \
    --val-fraction "${VAL_FRACTION}" \
    --test-fraction "${TEST_FRACTION}" \
    --seed "${SEED}" \
    --nan-fill-value "${NAN_FILL_VALUE}" 2>&1 | tee "${prep_log}"

  if [ ! -s "${embeddings_npy}" ]; then
    echo "Expected embedding cache was not created: ${embeddings_npy}" >&2
    return 1
  fi
  echo "######## EDNA_NMF_PREPARE_EMBEDDINGS_END ${assay} ########"
}

run_case() {
  local assay="$1"
  local k="$2"
  local feature_mode="$3"
  local manifest_csv="$4"
  local extra_scores="$5"
  local embeddings_npy="$6"
  local target_columns
  target_columns="$(target_columns_for_k "${k}")"
  local run_name="${assay}_k${k}_${feature_mode}"
  local out_dir="${BASE_OUT_DIR}/${run_name}"
  local log_path="${BASE_OUT_DIR}/logs/${run_name}.log"
  local status="ok"

  echo ""
  echo "######## EDNA_NMF_SCREEN_BEGIN ${run_name} ########"
  echo "manifest_csv=${manifest_csv}"
  echo "extra_scores=${extra_scores}"
  echo "embeddings_npy=${embeddings_npy:-none}"
  echo "target_columns=${target_columns}"
  echo "out_dir=${out_dir}"

  EXTRA_ARGS=()
  if [ -n "${extra_scores}" ] && [ -f "${extra_scores}" ]; then
    EXTRA_ARGS=(--extra-scores "${extra_scores}")
  fi
  EMBEDDING_ARGS=()
  if { [ "${feature_mode}" = "satellite" ] || [ "${feature_mode}" = "all" ]; } && [ -s "${embeddings_npy}" ]; then
    EMBEDDING_ARGS=(--embeddings-npy "${embeddings_npy}")
  fi

  if ! "${PYTHON_BIN}" train_catboost_granite_edna_ecology.py \
    --manifest-csv "${manifest_csv}" \
    --out-dir "${out_dir}" \
    --model-name "${MODEL_NAME}" \
    "${LOCAL_FILE_ARGS[@]}" \
    "${TILE_ARGS[@]}" \
    "${SAVE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${EMBEDDING_ARGS[@]}" \
    --target-columns ${target_columns} \
    --feature-mode "${feature_mode}" \
    --metadata-preset "${METADATA_PRESET}" \
    --embedding-batch-size "${EMBEDDING_BATCH_SIZE}" \
    --iterations "${ITERATIONS}" \
    --learning-rate "${LEARNING_RATE}" \
    --depth "${DEPTH}" \
    --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
    --verbose-every "${VERBOSE_EVERY}" \
    --val-fraction "${VAL_FRACTION}" \
    --test-fraction "${TEST_FRACTION}" \
    --seed "${SEED}" \
    --nan-fill-value "${NAN_FILL_VALUE}" 2>&1 | tee "${log_path}"; then
    status="failed"
  fi

  echo "${assay},${k},${feature_mode},${manifest_csv},${extra_scores},${embeddings_npy},${out_dir},${out_dir}/summary.csv,${log_path},${status}" >> "${RUN_INDEX}"
  echo "######## EDNA_NMF_SCREEN_END ${run_name} status=${status} ########"
}

for assay in ${ASSAYS}; do
  manifest_csv="edna_granite_nmf_${assay}_${TRANSFORM}_manifest.csv"
  embeddings_npy="${EMBEDDING_CACHE_DIR}/${assay}_${TRANSFORM}_granite_pooled_embeddings.npy"
  if [ ! -f "${manifest_csv}" ]; then
    fallback="edna_granite_ecology_${assay}_${TRANSFORM}_manifest.csv"
    if [ -f "${fallback}" ]; then
      manifest_csv="${fallback}"
    fi
  fi
  if [ ! -f "${manifest_csv}" ]; then
    echo "Skipping ${assay}; missing manifest: ${manifest_csv}" >&2
    continue
  fi

  if [[ " ${FEATURE_MODES} " == *" satellite "* ]] || [[ " ${FEATURE_MODES} " == *" all "* ]]; then
    prepare_embeddings "${assay}" "${manifest_csv}" "${embeddings_npy}"
  fi

  for k in ${K_VALUES}; do
    extra_scores="${assay}_${TRANSFORM}_nmf_k${k}_scores.csv"
    if [ ! -f "${extra_scores}" ]; then
      echo "NMF score file not found; manifest must already contain NMF1..NMF${k}: ${extra_scores}" >&2
      extra_scores=""
    fi
    for feature_mode in ${FEATURE_MODES}; do
      run_case "${assay}" "${k}" "${feature_mode}" "${manifest_csv}" "${extra_scores}" "${embeddings_npy}"
    done
  done
done

"${PYTHON_BIN}" - "${RUN_INDEX}" "${BASE_OUT_DIR}/edna_nmf_screen_summary.csv" "${BASE_OUT_DIR}/edna_nmf_screen_target_summary.csv" <<'PY'
import csv
import math
import sys
from pathlib import Path

run_index = Path(sys.argv[1])
summary_out = Path(sys.argv[2])
target_out = Path(sys.argv[3])

def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

with run_index.open(newline="") as f:
    runs = list(csv.DictReader(f))

summary_rows = []
target_rows = []
for run in runs:
    rows = read_rows(Path(run["summary_csv"]))
    for row in rows:
        combined = {**run, **row}
        target_rows.append(combined)
    metric_cols = ["test_r2", "test_rmse", "test_mae", "val_r2", "val_rmse", "val_mae"]
    out = dict(run)
    out["target_count"] = len(rows)
    for col in metric_cols:
        vals = []
        for row in rows:
            try:
                val = float(row.get(col, "nan"))
            except ValueError:
                val = math.nan
            if math.isfinite(val):
                vals.append(val)
        out[f"mean_{col}"] = sum(vals) / len(vals) if vals else "nan"
    summary_rows.append(out)

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0])
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

write(summary_out, summary_rows)
write(target_out, target_rows)

print("")
print("=== eDNA NMF CatBoost Screen Summary ===", flush=True)
for row in sorted(summary_rows, key=lambda r: float(r["mean_test_r2"]) if str(r["mean_test_r2"]) != "nan" else -999, reverse=True)[:20]:
    print(
        f"test_r2={row['mean_test_r2']}\tval_r2={row['mean_val_r2']}\t"
        f"{row['assay']} k={row['k']} mode={row['feature_mode']} status={row['status']} out={row['out_dir']}",
        flush=True,
    )
print(f"Wrote summary: {summary_out}", flush=True)
print(f"Wrote target summary: {target_out}", flush=True)
PY

echo "Job finished: $(date)"
