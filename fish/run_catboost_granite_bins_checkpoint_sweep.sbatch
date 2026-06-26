#!/bin/bash
#SBATCH --job-name=cb_gr_ckpt_sweep
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=catboost_granite_bins_checkpoint_sweep_%j.out
#SBATCH --error=catboost_granite_bins_checkpoint_sweep_%j.err

set -euo pipefail

echo "Job started: $(date)"
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

DATASET="${1:-${DATASET:-combined}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CHECKPOINT_DIRS="${CHECKPOINT_DIRS:-model_runs/granite_proper_mae_lora_attention_r8_20260623 model_runs/granite_proper_mae_conservative_20260623}"
CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-checkpoint_epoch*.pt}"
BASE_OUT_DIR="${OUT_DIR:-model_runs/catboost_granite_${DATASET}_checkpoint_sweep}"
INCLUDE_ECOLOGY_CASES="${INCLUDE_ECOLOGY_CASES:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
export HF_HOME="${HF_HOME:-../hf_cache}"

echo "Dataset: ${DATASET}"
echo "Checkpoint dirs: ${CHECKPOINT_DIRS}"
echo "Checkpoint glob: ${CHECKPOINT_GLOB}"
echo "Base output dir: ${BASE_OUT_DIR}"
echo "Include ecology cases: ${INCLUDE_ECOLOGY_CASES}"
echo "HF_HOME: ${HF_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

mkdir -p "${BASE_OUT_DIR}/logs"
CHECKPOINT_INDEX="${BASE_OUT_DIR}/checkpoint_index.csv"
echo "checkpoint_dir,checkpoint_path,checkpoint_tag,out_dir,status,summary_csv,target_summary_csv,log_path" > "${CHECKPOINT_INDEX}"

sanitize_tag() {
  local text="$1"
  text="${text%.pt}"
  text="${text//\//_}"
  text="${text//[^A-Za-z0-9_.-]/_}"
  echo "${text}"
}

checkpoint_count=0
while IFS= read -r checkpoint_path; do
  checkpoint_count=$((checkpoint_count + 1))
  checkpoint_dir="$(dirname "${checkpoint_path}")"
  dir_tag="$(sanitize_tag "${checkpoint_dir}")"
  ckpt_tag="$(sanitize_tag "$(basename "${checkpoint_path}")")"
  checkpoint_tag="${dir_tag}_${ckpt_tag}"
  run_out_dir="${BASE_OUT_DIR}/${checkpoint_tag}"
  log_path="${BASE_OUT_DIR}/logs/${checkpoint_tag}.log"
  summary_csv="${run_out_dir}/catboost_granite_housekeeping_summary.csv"
  target_summary_csv="${run_out_dir}/catboost_granite_housekeeping_target_summary.csv"

  echo ""
  echo "######## CATBOOST_GRANITE_CHECKPOINT_SWEEP_BEGIN ${checkpoint_tag} ########"
  echo "checkpoint_path=${checkpoint_path}"
  echo "run_out_dir=${run_out_dir}"
  echo "log_path=${log_path}"

  if BACKBONE_CHECKPOINT="${checkpoint_path}" \
     CHECKPOINT_TAG="${checkpoint_tag}" \
     OUT_DIR="${run_out_dir}" \
     INCLUDE_ECOLOGY_CASES="${INCLUDE_ECOLOGY_CASES}" \
     bash run_catboost_granite_bins_housekeeping_grid.sbatch "${DATASET}" 2>&1 | tee "${log_path}"; then
    status="ok"
  else
    status="failed"
    echo "Checkpoint run failed: ${checkpoint_path}" >&2
    if [ "${CONTINUE_ON_ERROR}" != "1" ]; then
      echo "${checkpoint_dir},${checkpoint_path},${checkpoint_tag},${run_out_dir},${status},${summary_csv},${target_summary_csv},${log_path}" >> "${CHECKPOINT_INDEX}"
      exit 1
    fi
  fi

  echo "${checkpoint_dir},${checkpoint_path},${checkpoint_tag},${run_out_dir},${status},${summary_csv},${target_summary_csv},${log_path}" >> "${CHECKPOINT_INDEX}"
  echo "######## CATBOOST_GRANITE_CHECKPOINT_SWEEP_END ${checkpoint_tag} status=${status} ########"
done < <(
  for checkpoint_dir in ${CHECKPOINT_DIRS}; do
    if [ -d "${checkpoint_dir}" ]; then
      find "${checkpoint_dir}" -maxdepth 1 -type f -name "${CHECKPOINT_GLOB}" -print
    else
      echo "Missing checkpoint dir: ${checkpoint_dir}" >&2
    fi
  done | sort -V
)

if [ "${checkpoint_count}" -eq 0 ]; then
  echo "No checkpoints found. Check CHECKPOINT_DIRS and CHECKPOINT_GLOB." >&2
  exit 2
fi

"${PYTHON_BIN}" - "${CHECKPOINT_INDEX}" "${BASE_OUT_DIR}/checkpoint_sweep_summary.csv" "${BASE_OUT_DIR}/checkpoint_sweep_target_summary.csv" <<'PY'
import csv
import math
import sys
from pathlib import Path

index_csv = Path(sys.argv[1])
summary_out = Path(sys.argv[2])
target_out = Path(sys.argv[3])

def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

with index_csv.open(newline="") as f:
    index_rows = list(csv.DictReader(f))

summary_rows = []
target_rows = []
for index in index_rows:
    meta = {
        "checkpoint_dir": index["checkpoint_dir"],
        "checkpoint_path": index["checkpoint_path"],
        "checkpoint_tag": index["checkpoint_tag"],
        "checkpoint_status": index["status"],
    }
    for row in read_csv(Path(index["summary_csv"])):
        summary_rows.append({**meta, **row})
    for row in read_csv(Path(index["target_summary_csv"])):
        target_rows.append({**meta, **row})

def write_rows(path, rows):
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

write_rows(summary_out, summary_rows)
write_rows(target_out, target_rows)

def parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan

def top_rows(metric, n=12):
    rows = [row for row in summary_rows if math.isfinite(parse_float(row.get(metric)))]
    rows.sort(key=lambda row: parse_float(row.get(metric)), reverse=True)
    return rows[:n]

print("")
print("=== CatBoost Granite Checkpoint Sweep Summary ===", flush=True)
print(f"Checkpoints in index: {len(index_rows)}", flush=True)
print(f"Summary rows: {len(summary_rows)}", flush=True)
print(f"Target rows: {len(target_rows)}", flush=True)
for metric in ("mean_test_hotspot_auprc_present_only", "mean_val_hotspot_auprc_present_only", "mean_test_presence_auprc"):
    rows = top_rows(metric)
    if not rows:
        continue
    print("")
    print(f"Top by {metric}:", flush=True)
    for row in rows:
        print(
            f"{row.get(metric)}\t{row.get('checkpoint_tag')}\t{row.get('run_name')}\t"
            f"{row.get('feature_mode')}\tecology={row.get('include_ecology')}\t{row.get('out_dir')}",
            flush=True,
        )
print("")
print(f"Wrote sweep summary: {summary_out}", flush=True)
print(f"Wrote sweep target summary: {target_out}", flush=True)
PY

echo "Job finished: $(date)"
