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

export FEATURE_MODE="${FEATURE_MODE:-all}"
export MODEL_STRUCTURE="${MODEL_STRUCTURE:-hierarchical}"
export HIERARCHICAL_TRAINING_MODE="${HIERARCHICAL_TRAINING_MODE:-presence_then_hotspot}"
export HIERARCHICAL_HEAD_MODE="${HIERARCHICAL_HEAD_MODE:-dual_pool}"
export SHARED_HEAD_HIDDEN_DIM="${SHARED_HEAD_HIDDEN_DIM:-384}"
export PRESENCE_POOLING_MODE="${PRESENCE_POOLING_MODE:-spatial_tokens}"
export PRESENCE_NUM_SPATIAL_TOKENS="${PRESENCE_NUM_SPATIAL_TOKENS:-16}"
export PRESENCE_BRANCH_HIDDEN_DIM="${PRESENCE_BRANCH_HIDDEN_DIM:-384}"
export HOTSPOT_POOLING_MODE="${HOTSPOT_POOLING_MODE:-attention}"
export HOTSPOT_BRANCH_HIDDEN_DIM="${HOTSPOT_BRANCH_HIDDEN_DIM:-128}"
export METADATA_HIDDEN_DIM="${METADATA_HIDDEN_DIM:-256}"
export METADATA_EMBEDDING_DIM="${METADATA_EMBEDDING_DIM:-256}"
export WANDB="${WANDB:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_GROUP="${WANDB_GROUP:-basis256_dualpool_all_${DATASET}}"
export WANDB_TAGS="${WANDB_TAGS:-basis256 dual-pool spatial16 attention hotspot128 feature-all candidate-model}"
export OUT_DIR="${OUT_DIR:-model_runs/granite_${DATASET}_bins_basis256_dualpool_all}"

export METADATA_FEATURES="${METADATA_FEATURES:-fish_lat fish_lon tile_lat tile_lon match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos tile_dayofyear_sin tile_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 tile_lat_sin_f1 tile_lat_cos_f1 tile_lat_sin_f2 tile_lat_cos_f2 tile_lat_sin_f4 tile_lat_cos_f4 tile_lon_sin_f1 tile_lon_cos_f1 tile_lon_sin_f2 tile_lon_cos_f2 tile_lon_sin_f4 tile_lon_cos_f4}"

echo "Running candidate Granite fish bin model:"
echo "  dataset=${DATASET}"
echo "  feature_mode=${FEATURE_MODE}"
echo "  model_structure=${MODEL_STRUCTURE}"
echo "  hierarchical_training_mode=${HIERARCHICAL_TRAINING_MODE}"
echo "  hierarchical_head_mode=${HIERARCHICAL_HEAD_MODE}"
echo "  shared_head_hidden_dim=${SHARED_HEAD_HIDDEN_DIM}"
echo "  presence_pooling_mode=${PRESENCE_POOLING_MODE}"
echo "  presence_num_spatial_tokens=${PRESENCE_NUM_SPATIAL_TOKENS}"
echo "  presence_branch_hidden_dim=${PRESENCE_BRANCH_HIDDEN_DIM}"
echo "  hotspot_pooling_mode=${HOTSPOT_POOLING_MODE}"
echo "  hotspot_branch_hidden_dim=${HOTSPOT_BRANCH_HIDDEN_DIM}"
echo "  metadata_hidden_dim=${METADATA_HIDDEN_DIM}"
echo "  metadata_embedding_dim=${METADATA_EMBEDDING_DIM}"
echo "  out_dir=${OUT_DIR}"

exec bash run_granite_fish_bins.sbatch "${DATASET}"
