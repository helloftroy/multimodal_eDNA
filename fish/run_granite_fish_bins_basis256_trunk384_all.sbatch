#!/bin/bash
#SBATCH --job-name=granite_bins_best
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_fish_bins_basis256_trunk384_all_%j.out
#SBATCH --error=granite_fish_bins_basis256_trunk384_all_%j.err

set -euo pipefail

DATASET="${1:-${DATASET:-gf}}"

export FEATURE_MODE="all"
export MODEL_STRUCTURE="hierarchical"
export HIERARCHICAL_TRAINING_MODE="presence_then_hotspot"
export HIERARCHICAL_HEAD_MODE="shared"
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
export BATCH_SIZE="16"
export NUM_WORKERS="4"
export LR="1e-4"
export WEIGHT_DECAY="1e-4"
export HIDDEN_DIM="256"
export HEAD_ARCHITECTURE="original"
export DROPOUT="0.2"
export LABEL_SMOOTHING="0.0"
export VAL_FRACTION="0.2"
export TEST_FRACTION="0.2"
export TRAIN_BACKBONE="0"
export SEED="7"
export WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_GROUP="${WANDB_GROUP:-basis256_trunk384_all_${DATASET}}"
export WANDB_TAGS="${WANDB_TAGS:-basis256 trunk384 shared-pool feature-all candidate-model}"
export OUT_DIR="${OUT_DIR:-model_runs/granite_${DATASET}_bins_basis256_trunk384_all}"

export METADATA_FEATURES="match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 distance_to_shore_km log10_distance_to_shore_km ocean_depth_m log10_ocean_depth_m"

echo "Running candidate Granite fish bin model:"
echo "  dataset=${DATASET}"
echo "  feature_mode=${FEATURE_MODE}"
echo "  model_structure=${MODEL_STRUCTURE}"
echo "  hierarchical_training_mode=${HIERARCHICAL_TRAINING_MODE}"
echo "  hierarchical_head_mode=${HIERARCHICAL_HEAD_MODE}"
echo "  shared_head_hidden_dim=${SHARED_HEAD_HIDDEN_DIM}"
echo "  pooling_mode=${POOLING_MODE}"
echo "  num_spatial_tokens=${NUM_SPATIAL_TOKENS}"
echo "  metadata_hidden_dim=${METADATA_HIDDEN_DIM}"
echo "  metadata_embedding_dim=${METADATA_EMBEDDING_DIM}"
echo "  epochs=${EPOCHS}"
echo "  batch_size=${BATCH_SIZE}"
echo "  lr=${LR}"
echo "  seed=${SEED}"
echo "  out_dir=${OUT_DIR}"
echo "  git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -f "gf_maxn_top10_granite_manifest.csv" ]; then
  echo "  gf_manifest_cksum=$(cksum gf_maxn_top10_granite_manifest.csv)"
fi

exec bash run_granite_fish_bins.sbatch "${DATASET}"
