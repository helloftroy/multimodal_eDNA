#!/bin/bash
#SBATCH --job-name=mlp_fish_grid
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=granite_fish_bins_mlp_housekeeping_grid_%j.out
#SBATCH --error=granite_fish_bins_mlp_housekeeping_grid_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-combined}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/granite_${DATASET}_bins_mlp_housekeeping_grid}"
SEED="${SEED:-7}"
INCLUDE_ECOLOGY_CASES="${INCLUDE_ECOLOGY_CASES:-auto}"

case "${DATASET}" in
  combined|all)
    PLAIN_MANIFEST="${PLAIN_MANIFEST:-combined_top10_granite_manifest.csv}"
    ECOLOGY_MANIFEST="${ECOLOGY_MANIFEST:-combined_top10_granite_manifest_ecology.csv}"
    TARGET_COLUMNS_FILE_DEFAULT="${TARGET_COLUMNS_FILE:-combined_top10_granite_targets.txt}"
    ECOLOGY_SELECTION_CSV_DEFAULT="${ECOLOGY_SELECTION_CSV:-combined_top10_granite_manifest_ecology.ecology_feature_selection.csv}"
    ;;
  gf|gf_maxn)
    PLAIN_MANIFEST="${PLAIN_MANIFEST:-gf_maxn_top10_granite_manifest.csv}"
    ECOLOGY_MANIFEST="${ECOLOGY_MANIFEST:-gf_maxn_top10_granite_manifest_ecology.csv}"
    TARGET_COLUMNS_FILE_DEFAULT="${TARGET_COLUMNS_FILE:-}"
    ECOLOGY_SELECTION_CSV_DEFAULT="${ECOLOGY_SELECTION_CSV:-gf_maxn_top10_granite_manifest_ecology.ecology_feature_selection.csv}"
    ;;
  *)
    echo "Unknown DATASET='${DATASET}'. Use one of: combined, gf." >&2
    exit 2
    ;;
esac

if [ "${INCLUDE_ECOLOGY_CASES}" = "auto" ]; then
  if [ -f "${ECOLOGY_MANIFEST}" ]; then
    INCLUDE_ECOLOGY_CASES="1"
  else
    INCLUDE_ECOLOGY_CASES="0"
    echo "Ecology manifest not found; running no-ecology MLP cases only: ${ECOLOGY_MANIFEST}"
  fi
fi

mkdir -p "${BASE_OUT_DIR}/logs"
RUN_INDEX="${BASE_OUT_DIR}/run_index.csv"
echo "run_name,feature_mode,ecology_fusion_mode,manifest_csv,out_dir,log_path" > "${RUN_INDEX}"

DEFAULT_METADATA_FEATURES="source_dataset gear region sub_region match_day_gap match_distance_km fish_dayofyear_sin fish_dayofyear_cos fish_lat_sin_f1 fish_lat_cos_f1 fish_lat_sin_f2 fish_lat_cos_f2 fish_lat_sin_f4 fish_lat_cos_f4 fish_lon_sin_f1 fish_lon_cos_f1 fish_lon_sin_f2 fish_lon_cos_f2 fish_lon_sin_f4 fish_lon_cos_f4 distance_to_shore_km log10_distance_to_shore_km ocean_depth_m log10_ocean_depth_m"
MLP_METADATA_FEATURES="${MLP_METADATA_FEATURES:-${DEFAULT_METADATA_FEATURES}}"

run_case() {
  local run_name="$1"
  local feature_mode="$2"
  local ecology_fusion_mode="$3"
  local manifest_csv="$4"

  local out_dir="${BASE_OUT_DIR}/${run_name}"
  local log_path="${BASE_OUT_DIR}/logs/${run_name}.log"
  local metadata_features=""
  local ecology_selection_csv=""
  if [ "${feature_mode}" = "metadata" ] || [ "${feature_mode}" = "all" ]; then
    metadata_features="${MLP_METADATA_FEATURES}"
  fi
  if [ "${ecology_fusion_mode}" != "none" ]; then
    ecology_selection_csv="${ECOLOGY_SELECTION_CSV_DEFAULT}"
  fi

  echo ""
  echo "######## GRANITE_MLP_GRID_BEGIN ${run_name} ########"
  echo "feature_mode=${feature_mode}"
  echo "ecology_fusion_mode=${ecology_fusion_mode}"
  echo "manifest_csv=${manifest_csv}"
  echo "metadata_features=${metadata_features:-none}"
  echo "out_dir=${out_dir}"
  echo "log_path=${log_path}"

  FEATURE_MODE="${feature_mode}" \
  MODEL_STRUCTURE="hierarchical" \
  HIERARCHICAL_TRAINING_MODE="presence_then_hotspot" \
  SHARED_HEAD_HIDDEN_DIM="384" \
  POOLING_MODE="mean" \
  NUM_SPATIAL_TOKENS="16" \
  METADATA_HIDDEN_DIM="256" \
  METADATA_EMBEDDING_DIM="256" \
  ORDINAL_LOSS="ce" \
  HOTSPOT_QUANTILE="0.75" \
  HOTSPOT_LOSS_WEIGHT="1.0" \
  EPOCHS="${EPOCHS:-20}" \
  PRESENCE_EPOCHS="${PRESENCE_EPOCHS:-0}" \
  HOTSPOT_EPOCHS="${HOTSPOT_EPOCHS:-0}" \
  BATCH_SIZE="${BATCH_SIZE:-16}" \
  NUM_WORKERS="${NUM_WORKERS:-4}" \
  LR="${LR:-1e-4}" \
  WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}" \
  HIDDEN_DIM="256" \
  HEAD_ARCHITECTURE="original" \
  DROPOUT="${DROPOUT:-0.2}" \
  LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.0}" \
  VAL_FRACTION="${VAL_FRACTION:-0.2}" \
  TEST_FRACTION="${TEST_FRACTION:-0.2}" \
  TRAIN_BACKBONE="${TRAIN_BACKBONE:-0}" \
  SEED="${SEED}" \
  MANIFEST_CSV="${manifest_csv}" \
  TARGET_COLUMNS_FILE="${TARGET_COLUMNS_FILE_DEFAULT}" \
  METADATA_FEATURES="${metadata_features}" \
  ECOLOGY_FUSION_MODE="${ecology_fusion_mode}" \
  ECOLOGY_SELECTION_CSV="${ecology_selection_csv}" \
  ECOLOGY_HIDDEN_DIM="${ECOLOGY_HIDDEN_DIM:-128}" \
  ECOLOGY_EMBEDDING_DIM="${ECOLOGY_EMBEDDING_DIM:-64}" \
  OUT_DIR="${out_dir}" \
  SAVE_ARTIFACTS="${SAVE_ARTIFACTS:-0}" \
  WANDB="${WANDB:-1}" \
  WANDB_MODE="${WANDB_MODE:-offline}" \
  WANDB_GROUP="${WANDB_GROUP:-mlp_housekeeping_${DATASET}}" \
  WANDB_RUN_NAME="${run_name}" \
  WANDB_TAGS="${WANDB_TAGS:-mlp-housekeeping combined-fish}" \
  bash run_granite_fish_bins.sbatch "${DATASET}" 2>&1 | tee "${log_path}"

  echo "${run_name},${feature_mode},${ecology_fusion_mode},${manifest_csv},${out_dir},${log_path}" >> "${RUN_INDEX}"
  echo "######## GRANITE_MLP_GRID_END ${run_name} ########"
}

run_case "01_metadata_only_no_ecology" "metadata" "none" "${PLAIN_MANIFEST}"
run_case "02_satellite_only_no_ecology" "satellite" "none" "${PLAIN_MANIFEST}"
run_case "03_satellite_plus_metadata_no_ecology" "all" "none" "${PLAIN_MANIFEST}"
if [ "${INCLUDE_ECOLOGY_CASES}" = "1" ]; then
  run_case "04_satellite_plus_metadata_plus_ecology_separate" "all" "separate" "${ECOLOGY_MANIFEST}"
  run_case "05_satellite_plus_metadata_plus_ecology_metadata" "all" "metadata" "${ECOLOGY_MANIFEST}"
else
  echo "Skipped ecology MLP cases because INCLUDE_ECOLOGY_CASES=${INCLUDE_ECOLOGY_CASES}."
fi

"${PYTHON_BIN}" - "${RUN_INDEX}" "${BASE_OUT_DIR}/mlp_housekeeping_summary.csv" "${BASE_OUT_DIR}/mlp_housekeeping_target_summary.csv" <<'PY'
import csv
import math
import sys
from pathlib import Path

run_index = Path(sys.argv[1])
summary_csv = Path(sys.argv[2])
target_csv = Path(sys.argv[3])

def parse_value(text):
    if text == "nan":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return text

def mean(values):
    vals = [float(v) for v in values if isinstance(v, (float, int)) and not math.isnan(float(v))]
    return sum(vals) / len(vals) if vals else math.nan

metric_keys = [
    "presence_prevalence",
    "presence_auroc",
    "presence_auprc",
    "hotspot_prevalence_present_only",
    "hotspot_auprc_present_only",
    "bin_accuracy",
]

with run_index.open(newline="") as f:
    runs = list(csv.DictReader(f))

target_rows = []
for run in runs:
    log_path = Path(run["log_path"])
    if not log_path.exists():
        continue
    for line in log_path.read_text(errors="replace").splitlines():
        if not line.startswith("FINAL_BIN_METRIC"):
            continue
        parts = line.split("\t")[1:]
        parsed = {}
        for part in parts:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            parsed[key] = parse_value(value)
        if parsed.get("split") not in {"val", "test"}:
            continue
        target_rows.append({**run, **parsed})

summary_rows = []
for run in runs:
    for split in ("val", "test"):
        rows = [row for row in target_rows if row["run_name"] == run["run_name"] and row.get("split") == split]
        if not rows:
            continue
        out = {**run, "split": split, "target_count": len(rows)}
        for key in metric_keys:
            out[f"mean_{key}"] = mean([row.get(key) for row in rows])
        summary_rows.append(out)

def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

write_rows(summary_csv, summary_rows)
write_rows(target_csv, target_rows)

print("\n=== MLP Housekeeping Summary ===", flush=True)
for row in summary_rows:
    if row["split"] != "test":
        continue
    print(
        f"{row['run_name']} split=test "
        f"targets={row['target_count']} "
        f"mean_presence_auprc={row['mean_presence_auprc']:.4f} "
        f"mean_hotspot_auprc_present_only={row['mean_hotspot_auprc_present_only']:.4f} "
        f"mean_bin_accuracy={row['mean_bin_accuracy']:.4f}",
        flush=True,
    )
print(f"Wrote: {summary_csv}", flush=True)
print(f"Wrote: {target_csv}", flush=True)
PY

echo "Job finished: $(date)"
