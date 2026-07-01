#!/bin/bash
#SBATCH --job-name=edna_nmf_bridge
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=edna_nmf_bridge_%j.out
#SBATCH --error=edna_nmf_bridge_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-gf}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN="${DRY_RUN:-0}"
OUT_DIR="${OUT_DIR:-model_runs/edna_nmf_bridge_${DATASET}}"
RESULTS_CSV="${RESULTS_CSV:-${OUT_DIR}/edna_nmf_bridge_results.csv}"
BRIDGE_SUMMARY_CSV="${BRIDGE_SUMMARY_CSV:-${OUT_DIR}/edna_nmf_bridge_quality_summary.csv}"
TARGET_METRICS_CSV="${TARGET_METRICS_CSV:-${OUT_DIR}/edna_nmf_bridge_target_metrics.csv}"
NMF_DIR="${NMF_DIR:-}"
if [ -z "${NMF_DIR}" ]; then
  if [ -f "../eDNA_processing/16s_hellinger_nmf_k10_scores.csv" ] && [ -f "../eDNA_processing/16s_replicate_averaged_metadata.csv" ]; then
    NMF_DIR="../eDNA_processing"
  else
    NMF_DIR="../eDNA_data_sources/processed/hellinger_nmf_exports"
  fi
fi
EDNA_EMBEDDINGS_NPY="${EDNA_EMBEDDINGS_NPY:-}"
EDNA_EMBEDDING_MANIFEST_CSV="${EDNA_EMBEDDING_MANIFEST_CSV:-}"
FISH_EMBEDDINGS_NPY="${FISH_EMBEDDINGS_NPY:-}"
FISH_BUNDLE="${FISH_BUNDLE:-}"
FISH_TARGET_COLUMNS="${FISH_TARGET_COLUMNS:-}"
FISH_TARGET_COLUMNS_FILE="${FISH_TARGET_COLUMNS_FILE:-}"
MAX_FISH_TARGETS="${MAX_FISH_TARGETS:-10}"
MIN_FISH_ROWS="${MIN_FISH_ROWS:-50}"
GENE_TYPES="${GENE_TYPES:-16S 18S}"
K_VALUES="${K_VALUES:-5 10 15 20}"
TARGET_REPRESENTATIONS="${TARGET_REPRESENTATIONS:-soft_assign soft_probs full_loadings}"
BRIDGE_FEATURE_SETS="${BRIDGE_FEATURE_SETS:-spatio_only spatio_granite}"
FISH_FEATURE_COMBOS="${FISH_FEATURE_COMBOS:-fish_metadata_baseline fish_granite_baseline edna_only spatio_plus_edna granite_plus_edna}"
FISH_TARGET_REPORT_CSV="${FISH_TARGET_REPORT_CSV:-${OUT_DIR}/fish_target_report.csv}"
FISH_SPLIT_REPORT_CSV="${FISH_SPLIT_REPORT_CSV:-${OUT_DIR}/fish_split_bin_prevalence.csv}"
TARGET_PROBE_ONLY="${TARGET_PROBE_ONLY:-0}"
CV_FOLDS="${CV_FOLDS:-5}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
ITERATIONS="${ITERATIONS:-500}"
LEARNING_RATE="${LEARNING_RATE:-0.05}"
DEPTH="${DEPTH:-6}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-50}"
VERBOSE_EVERY="${VERBOSE_EVERY:-100}"
SEED="${SEED:-7}"
TOP_N="${TOP_N:-10}"

case "${DATASET}" in
  gf|gf_maxn)
    FISH_CSV="${FISH_CSV:-gf_maxn_top10_granite_manifest.csv}"
    ;;
  fwc|fwc_fim)
    FISH_CSV="${FISH_CSV:-fwc_fim_top10_granite_manifest.csv}"
    ;;
  crcp|crcp_long)
    FISH_CSV="${FISH_CSV:-crcp_top10_granite_manifest.csv}"
    ;;
  combined|all)
    FISH_CSV="${FISH_CSV:-combined_top10_granite_manifest.csv}"
    FISH_TARGET_COLUMNS_FILE="${FISH_TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp, combined." >&2
    exit 2
    ;;
esac

mkdir -p "${OUT_DIR}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Dataset: ${DATASET}"
echo "Fish CSV: ${FISH_CSV}"
echo "Fish bundle: ${FISH_BUNDLE:-none}"
echo "Fish embeddings npy: ${FISH_EMBEDDINGS_NPY:-none}"
echo "eDNA embeddings npy pattern: ${EDNA_EMBEDDINGS_NPY:-none}"
echo "eDNA embedding manifest pattern: ${EDNA_EMBEDDING_MANIFEST_CSV:-none}"
echo "NMF dir: ${NMF_DIR}"
echo "Output dir: ${OUT_DIR}"
echo "Results CSV: ${RESULTS_CSV}"
echo "Bridge quality summary CSV: ${BRIDGE_SUMMARY_CSV}"
echo "Target metrics CSV: ${TARGET_METRICS_CSV}"
echo "Dry run: ${DRY_RUN}"
echo "Gene types: ${GENE_TYPES}"
echo "K values: ${K_VALUES}"
echo "Target representations: ${TARGET_REPRESENTATIONS}"
echo "Bridge feature sets: ${BRIDGE_FEATURE_SETS}"
echo "Fish feature combos: ${FISH_FEATURE_COMBOS}"
echo "Fish target columns: ${FISH_TARGET_COLUMNS:-infer}"
echo "Fish target columns file: ${FISH_TARGET_COLUMNS_FILE:-none}"
echo "Fish target report CSV: ${FISH_TARGET_REPORT_CSV}"
echo "Fish split report CSV: ${FISH_SPLIT_REPORT_CSV}"
echo "Target probe only: ${TARGET_PROBE_ONLY}"
echo "Max fish targets: ${MAX_FISH_TARGETS}"
echo "Fish split fractions: val=${VAL_FRACTION} test=${TEST_FRACTION}"
echo "Legacy CV folds arg: ${CV_FOLDS}"
echo "Iterations: ${ITERATIONS}"
echo "Seed: ${SEED}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

FISH_SOURCE_ARGS=()
if [ -n "${FISH_BUNDLE}" ]; then
  FISH_SOURCE_ARGS=(--fish-bundle "${FISH_BUNDLE}")
else
  FISH_SOURCE_ARGS=(--fish-csv "${FISH_CSV}")
fi

FISH_EMBEDDING_ARGS=()
if [ -n "${FISH_EMBEDDINGS_NPY}" ]; then
  FISH_EMBEDDING_ARGS=(--fish-embeddings-npy "${FISH_EMBEDDINGS_NPY}")
fi

EDNA_EMBEDDING_ARGS=()
if [ -n "${EDNA_EMBEDDINGS_NPY}" ]; then
  EDNA_EMBEDDING_ARGS=(--edna-embeddings-npy "${EDNA_EMBEDDINGS_NPY}")
  if [ -n "${EDNA_EMBEDDING_MANIFEST_CSV}" ]; then
    EDNA_EMBEDDING_ARGS+=(--edna-embedding-manifest-csv "${EDNA_EMBEDDING_MANIFEST_CSV}")
  fi
fi

TARGET_ARGS=()
if [ -n "${FISH_TARGET_COLUMNS}" ]; then
  read -r -a FISH_TARGET_ARRAY <<< "${FISH_TARGET_COLUMNS}"
  TARGET_ARGS=(--fish-target-columns "${FISH_TARGET_ARRAY[@]}")
elif [ -n "${FISH_TARGET_COLUMNS_FILE}" ]; then
  TARGET_ARGS=(--fish-target-columns-file "${FISH_TARGET_COLUMNS_FILE}")
fi

GRID_ARGS=()
if [ "${TARGET_PROBE_ONLY}" = "1" ]; then
  GRID_ARGS=(--target-probe-only)
elif [ "${DRY_RUN}" = "1" ]; then
  GRID_ARGS=(--dry_run)
else
  read -r -a GENE_TYPE_ARRAY <<< "${GENE_TYPES}"
  read -r -a K_VALUE_ARRAY <<< "${K_VALUES}"
  read -r -a TARGET_REP_ARRAY <<< "${TARGET_REPRESENTATIONS}"
  read -r -a BRIDGE_FEATURE_ARRAY <<< "${BRIDGE_FEATURE_SETS}"
  read -r -a FISH_COMBO_ARRAY <<< "${FISH_FEATURE_COMBOS}"
  GRID_ARGS=(
    --gene-types "${GENE_TYPE_ARRAY[@]}"
    --k-values "${K_VALUE_ARRAY[@]}"
    --target-representations "${TARGET_REP_ARRAY[@]}"
    --bridge-feature-sets "${BRIDGE_FEATURE_ARRAY[@]}"
    --fish-feature-combos "${FISH_COMBO_ARRAY[@]}"
  )
fi

"${PYTHON_BIN}" edna_nmf_bridge.py \
  "${FISH_SOURCE_ARGS[@]}" \
  "${FISH_EMBEDDING_ARGS[@]}" \
  "${EDNA_EMBEDDING_ARGS[@]}" \
  "${TARGET_ARGS[@]}" \
  "${GRID_ARGS[@]}" \
  --nmf-dir "${NMF_DIR}" \
  --out-dir "${OUT_DIR}" \
  --results-csv "${RESULTS_CSV}" \
  --bridge-summary-csv "${BRIDGE_SUMMARY_CSV}" \
  --target-metrics-csv "${TARGET_METRICS_CSV}" \
  --fish-target-report-csv "${FISH_TARGET_REPORT_CSV}" \
  --fish-split-report-csv "${FISH_SPLIT_REPORT_CSV}" \
  --max-fish-targets "${MAX_FISH_TARGETS}" \
  --min-fish-rows "${MIN_FISH_ROWS}" \
  --cv-folds "${CV_FOLDS}" \
  --val-fraction "${VAL_FRACTION}" \
  --test-fraction "${TEST_FRACTION}" \
  --iterations "${ITERATIONS}" \
  --learning-rate "${LEARNING_RATE}" \
  --depth "${DEPTH}" \
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}" \
  --verbose-every "${VERBOSE_EVERY}" \
  --seed "${SEED}" \
  --top-n "${TOP_N}"

echo "Results CSV: ${RESULTS_CSV}"
echo "Job finished: $(date)"
