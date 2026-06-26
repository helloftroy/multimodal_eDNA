#!/bin/bash
#SBATCH --job-name=joint_gr_edna
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=joint_granite_edna_%A_%a.out
#SBATCH --error=joint_granite_edna_%A_%a.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-unset}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAINING_MODE="${TRAINING_MODE:-lora_joint}"
MODEL_NAME="${MODEL_NAME:-ibm-granite/granite-geospatial-ocean}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"

# Defaults match the generated manifests already used by the other fish/eDNA
# jobs. Override FISH_CSVS to run separate GF/CRCP/FWC manifests instead.
FISH_CSVS="${FISH_CSVS:-combined_top10_granite_manifest.csv}"
FISH_TARGET_COLUMNS_FILE="${FISH_TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
EDNA_CSV="${EDNA_CSV:-}"
EDNA_16S_CSV="${EDNA_16S_CSV:-../eDNA_processing/edna_granite_nmf_16s_hellinger_manifest.csv}"
EDNA_18S_CSV="${EDNA_18S_CSV:-../eDNA_processing/edna_granite_nmf_18s_hellinger_manifest.csv}"
EDNA_16S_NMF_CSV="${EDNA_16S_NMF_CSV:-../eDNA_processing/16s_hellinger_nmf_k${NMF_K_16S:-15}_scores.csv}"
EDNA_18S_NMF_CSV="${EDNA_18S_NMF_CSV:-../eDNA_processing/18s_hellinger_nmf_k${NMF_K_18S:-15}_scores.csv}"
SPECIES_COLUMNS_FILE="${SPECIES_COLUMNS_FILE:-${FISH_TARGET_COLUMNS_FILE}}"

BASE_OUT_DIR="${OUT_DIR:-model_runs/joint_granite_edna}"
SEED="${SEED:-7}"
NMF_K_16S="${NMF_K_16S:-15}"
NMF_K_18S="${NMF_K_18S:-15}"

SHARED_DIM="${SHARED_DIM:-256}"
PRESENCE_HIDDEN="${PRESENCE_HIDDEN:-256}"
HOTSPOT_HIDDEN="${HOTSPOT_HIDDEN:-64}"
EDNA_HIDDEN="${EDNA_HIDDEN:-64}"
EDNA_BATCH_FRACTION="${EDNA_BATCH_FRACTION:-0.15}"
LAMBDA_EDNA="${LAMBDA_EDNA:-0.5}"
LAMBDA_PRESENCE="${LAMBDA_PRESENCE:-1.0}"
LAMBDA_HOTSPOT="${LAMBDA_HOTSPOT:-1.0}"
LAMBDA_EDNA_16S="${LAMBDA_EDNA_16S:-1.0}"
LAMBDA_EDNA_18S="${LAMBDA_EDNA_18S:-1.0}"

EPOCHS="${EPOCHS:-30}"
PHASE1_EPOCHS="${PHASE1_EPOCHS:-20}"
PHASE2_EPOCHS="${PHASE2_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
DROPOUT_RATE="${DROPOUT_RATE:-0.2}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
NAN_FILL_VALUE="${NAN_FILL_VALUE:-0.0}"
LOG_EVERY_STEPS="${LOG_EVERY_STEPS:-50}"

LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
UNFREEZE_LAST_N="${UNFREEZE_LAST_N:-2}"

BASELINE_METRICS_CSV="${BASELINE_METRICS_CSV:-}"
export HF_HOME="${HF_HOME:-../hf_cache}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# Optional lightweight grid. Submit with:
#   USE_ARRAY_GRID=1 sbatch --array=0-26 run_joint_granite_edna.sbatch
# Grid axes:
#   training_mode: lora_joint by default, or set GRID_TRAINING_MODES
#   shared_dim: 128, 256, 384
#   edna_batch_fraction: 0.10, 0.15, 0.20
#   lambda_edna: 0.1, 0.5, 1.0
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ "${USE_ARRAY_GRID:-0}" = "1" ]; then
  read -r -a MODES <<< "${GRID_TRAINING_MODES:-lora_joint}"
  SHARED_DIMS=(128 256 384)
  EDNA_FRACTIONS=(0.10 0.15 0.20)
  LAMBDA_EDNAS=(0.1 0.5 1.0)
  GRID_SIZE=$((${#MODES[@]} * ${#SHARED_DIMS[@]} * ${#EDNA_FRACTIONS[@]} * ${#LAMBDA_EDNAS[@]}))
  if [ "${SLURM_ARRAY_TASK_ID}" -ge "${GRID_SIZE}" ]; then
    echo "Array task ${SLURM_ARRAY_TASK_ID} is outside grid size ${GRID_SIZE}; exiting."
    exit 0
  fi
  idx="${SLURM_ARRAY_TASK_ID}"
  LAMBDA_EDNA="${LAMBDA_EDNAS[$((idx % ${#LAMBDA_EDNAS[@]}))]}"
  idx=$((idx / ${#LAMBDA_EDNAS[@]}))
  EDNA_BATCH_FRACTION="${EDNA_FRACTIONS[$((idx % ${#EDNA_FRACTIONS[@]}))]}"
  idx=$((idx / ${#EDNA_FRACTIONS[@]}))
  SHARED_DIM="${SHARED_DIMS[$((idx % ${#SHARED_DIMS[@]}))]}"
  idx=$((idx / ${#SHARED_DIMS[@]}))
  TRAINING_MODE="${MODES[$((idx % ${#MODES[@]}))]}"
fi

RUN_NAME="${RUN_NAME:-${TRAINING_MODE}_shared${SHARED_DIM}_ednafrac${EDNA_BATCH_FRACTION}_lambdaedna${LAMBDA_EDNA}_seed${SEED}}"
OUT_DIR_FINAL="${BASE_OUT_DIR}/${RUN_NAME}"
mkdir -p "${OUT_DIR_FINAL}"

echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
echo "Training mode: ${TRAINING_MODE}"
echo "Fish CSVs: ${FISH_CSVS}"
echo "Fish target columns file: ${SPECIES_COLUMNS_FILE:-auto-infer}"
echo "eDNA CSV: ${EDNA_CSV:-unset}"
echo "eDNA 16S CSV: ${EDNA_16S_CSV:-unset}"
echo "eDNA 18S CSV: ${EDNA_18S_CSV:-unset}"
echo "eDNA 16S NMF CSV: ${EDNA_16S_NMF_CSV:-unset}"
echo "eDNA 18S NMF CSV: ${EDNA_18S_NMF_CSV:-unset}"
echo "Output dir: ${OUT_DIR_FINAL}"
echo "NMF K: 16S=${NMF_K_16S}, 18S=${NMF_K_18S}"
echo "Shared dim: ${SHARED_DIM}"
echo "Presence hidden: ${PRESENCE_HIDDEN}"
echo "Hotspot hidden: ${HOTSPOT_HIDDEN}"
echo "eDNA hidden: ${EDNA_HIDDEN}"
echo "eDNA batch fraction: ${EDNA_BATCH_FRACTION}"
echo "Lambda eDNA: ${LAMBDA_EDNA}"
echo "Epochs: ${EPOCHS}; phase1=${PHASE1_EPOCHS}; phase2=${PHASE2_EPOCHS}"
echo "Batch size: ${BATCH_SIZE}"
echo "LR: ${LR}"
echo "Local files only: ${LOCAL_FILES_ONLY}"
echo "HF_HOME: ${HF_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

read -r -a FISH_CSV_ARRAY <<< "${FISH_CSVS}"
for csv_path in "${FISH_CSV_ARRAY[@]}"; do
  if [ ! -f "${csv_path}" ]; then
    echo "Missing required CSV: ${csv_path}" >&2
    echo "Set FISH_CSVS to combined_top10_granite_manifest.csv or the separate generated fish manifests." >&2
    exit 2
  fi
done
if [ -n "${EDNA_CSV}" ]; then
  if [ ! -f "${EDNA_CSV}" ]; then
    echo "Missing required eDNA CSV: ${EDNA_CSV}" >&2
    exit 2
  fi
else
  for csv_path in "${EDNA_16S_CSV}" "${EDNA_18S_CSV}"; do
    if [ ! -f "${csv_path}" ]; then
      echo "Missing required eDNA assay manifest: ${csv_path}" >&2
      echo "Run the eDNA Granite NMF prepare jobs first, or override EDNA_16S_CSV/EDNA_18S_CSV." >&2
      exit 2
    fi
  done
  for csv_path in "${EDNA_16S_NMF_CSV}" "${EDNA_18S_NMF_CSV}"; do
    if [ -n "${csv_path}" ] && [ ! -f "${csv_path}" ]; then
      echo "NMF score CSV not found; will rely on NMF columns already present in manifest: ${csv_path}" >&2
    fi
  done
fi
if [ -n "${SPECIES_COLUMNS_FILE}" ] && [ ! -f "${SPECIES_COLUMNS_FILE}" ]; then
  echo "Fish target columns file not found; falling back to auto-inference: ${SPECIES_COLUMNS_FILE}" >&2
  SPECIES_COLUMNS_FILE=""
fi

MODE_ARGS=(--training-mode "${TRAINING_MODE}")
LOCAL_FILE_ARGS=()
if [ "${LOCAL_FILES_ONLY}" = "1" ]; then
  LOCAL_FILE_ARGS=(--local-files-only)
else
  LOCAL_FILE_ARGS=(--allow-download)
fi
SPECIES_ARGS=()
if [ -n "${SPECIES_COLUMNS_FILE}" ]; then
  SPECIES_ARGS=(--fish-target-columns-file "${SPECIES_COLUMNS_FILE}")
fi
BASELINE_ARGS=()
if [ -n "${BASELINE_METRICS_CSV}" ]; then
  BASELINE_ARGS=(--baseline-metrics-csv "${BASELINE_METRICS_CSV}")
fi
EDNA_ARGS=()
if [ -n "${EDNA_CSV}" ]; then
  EDNA_ARGS=(--edna-csv "${EDNA_CSV}")
else
  EDNA_ARGS=(--edna-16s-csv "${EDNA_16S_CSV}" --edna-18s-csv "${EDNA_18S_CSV}")
  if [ -f "${EDNA_16S_NMF_CSV}" ]; then
    EDNA_ARGS+=(--edna-16s-nmf-csv "${EDNA_16S_NMF_CSV}")
  fi
  if [ -f "${EDNA_18S_NMF_CSV}" ]; then
    EDNA_ARGS+=(--edna-18s-nmf-csv "${EDNA_18S_NMF_CSV}")
  fi
fi

"${PYTHON_BIN}" joint_granite_edna.py \
  --fish-csv "${FISH_CSV_ARRAY[@]}" \
  "${EDNA_ARGS[@]}" \
  "${SPECIES_ARGS[@]}" \
  "${MODE_ARGS[@]}" \
  "${LOCAL_FILE_ARGS[@]}" \
  "${BASELINE_ARGS[@]}" \
  --model-name "${MODEL_NAME}" \
  --shared-dim "${SHARED_DIM}" \
  --presence-hidden "${PRESENCE_HIDDEN}" \
  --hotspot-hidden "${HOTSPOT_HIDDEN}" \
  --edna-hidden "${EDNA_HIDDEN}" \
  --dropout-rate "${DROPOUT_RATE}" \
  --edna-batch-fraction "${EDNA_BATCH_FRACTION}" \
  --lambda-presence "${LAMBDA_PRESENCE}" \
  --lambda-hotspot "${LAMBDA_HOTSPOT}" \
  --lambda-edna-16s "${LAMBDA_EDNA_16S}" \
  --lambda-edna-18s "${LAMBDA_EDNA_18S}" \
  --lambda-edna "${LAMBDA_EDNA}" \
  --epochs "${EPOCHS}" \
  --phase1-epochs "${PHASE1_EPOCHS}" \
  --phase2-epochs "${PHASE2_EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --grad-clip "${GRAD_CLIP}" \
  --val-fraction "${VAL_FRACTION}" \
  --hotspot-quantile "${HOTSPOT_QUANTILE:-0.75}" \
  --lora-rank "${LORA_RANK}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --unfreeze-last-n "${UNFREEZE_LAST_N}" \
  --nmf-k-16s "${NMF_K_16S}" \
  --nmf-k-18s "${NMF_K_18S}" \
  --nan-fill-value "${NAN_FILL_VALUE}" \
  --seed "${SEED}" \
  --output-dir "${OUT_DIR_FINAL}" \
  --log-every-steps "${LOG_EVERY_STEPS}"

echo "Job finished: $(date)"
