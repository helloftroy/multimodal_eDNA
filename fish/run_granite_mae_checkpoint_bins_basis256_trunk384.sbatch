#!/bin/bash
#SBATCH --job-name=mae_bins_basis
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_mae_checkpoint_bins_basis256_trunk384_%j.out
#SBATCH --error=granite_mae_checkpoint_bins_basis256_trunk384_%j.err

set -euo pipefail

DATASET="${1:-${DATASET:-gf}}"

export FEATURE_MODE="all"
export MODEL_STRUCTURE="hierarchical"
export HIERARCHICAL_TRAINING_MODE="presence_then_hotspot"
export SHARED_HEAD_HIDDEN_DIM="384"
export POOLING_MODE="mean"
export NUM_SPATIAL_TOKENS="16"
export METADATA_HIDDEN_DIM="256"
export METADATA_EMBEDDING_DIM="256"
export ORDINAL_LOSS="ce"
export HOTSPOT_QUANTILE="0.75"
export HOTSPOT_LOSS_WEIGHT="1.0"
export EPOCHS="${EPOCHS:-20}"
export PRESENCE_EPOCHS="${PRESENCE_EPOCHS:-0}"
export HOTSPOT_EPOCHS="${HOTSPOT_EPOCHS:-0}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export LR="${LR:-1e-4}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
export HIDDEN_DIM="${HIDDEN_DIM:-256}"
export HEAD_ARCHITECTURE="${HEAD_ARCHITECTURE:-original}"
export DROPOUT="${DROPOUT:-0.2}"
export LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.0}"
export VAL_FRACTION="${VAL_FRACTION:-0.2}"
export TEST_FRACTION="${TEST_FRACTION:-0.2}"
export TRAIN_BACKBONE="${TRAIN_BACKBONE:-0}"
export SEED="${SEED:-7}"
export WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_GROUP="${WANDB_GROUP:-mae_checkpoint_basis256_trunk384_${DATASET}}"
export WANDB_TAGS="${WANDB_TAGS:-mae-checkpoint-bins basis256 trunk384 shared-pool feature-all}"
export OUT_DIR="${OUT_DIR:-model_runs/granite_mae_checkpoint_bins_basis256_trunk384_${DATASET}}"

export METADATA_FEATURES="match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 distance_to_shore_km log10_distance_to_shore_km ocean_depth_m log10_ocean_depth_m"

case "${DATASET}" in
  gf|gf_maxn)
    export MANIFEST_CSV="${MANIFEST_CSV:-gf_maxn_top10_granite_manifest.csv}"
    ;;
  fwc|fwc_fim)
    export MANIFEST_CSV="${MANIFEST_CSV:-fwc_fim_top3_granite_manifest.csv}"
    ;;
  crcp|crcp_long)
    export MANIFEST_CSV="${MANIFEST_CSV:-crcp_top3_granite_manifest.csv}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: gf, fwc_fim, crcp." >&2
    exit 2
    ;;
esac

echo "Running MAE checkpoint eval with candidate fish bin architecture:"
echo "  dataset=${DATASET}"
echo "  manifest_csv=${MANIFEST_CSV}"
echo "  checkpoint_dirs=${CHECKPOINT_DIRS:-model_runs/granite_mae_pretrain_lora;model_runs/granite_mae_pretrain_last2}"
echo "  checkpoint_glob=${CHECKPOINT_GLOB:-checkpoint_step*.pt}"
echo "  feature_mode=${FEATURE_MODE}"
echo "  model_structure=${MODEL_STRUCTURE}"
echo "  hierarchical_training_mode=${HIERARCHICAL_TRAINING_MODE}"
echo "  shared_head_hidden_dim=${SHARED_HEAD_HIDDEN_DIM}"
echo "  pooling_mode=${POOLING_MODE}"
echo "  metadata_hidden_dim=${METADATA_HIDDEN_DIM}"
echo "  metadata_embedding_dim=${METADATA_EMBEDDING_DIM}"
echo "  out_dir=${OUT_DIR}"
echo "  git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -f "${MANIFEST_CSV}" ]; then
  echo "  manifest_cksum=$(cksum "${MANIFEST_CSV}")"
fi

exec bash run_granite_mae_checkpoint_bins.sbatch
