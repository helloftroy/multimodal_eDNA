#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/Users/hellpark/miniforge3/bin/python}"
SHARDS="${SHARDS:-4}"
MAKE_MANIFEST="${MAKE_MANIFEST:-1}"
RETRY_FAILED="${RETRY_FAILED:-0}"
PRODUCTS_DIR="${PRODUCTS_DIR:-tree_model/products}"
SHARD_DIR="${SHARD_DIR:-tree_model/data/rescue_shards}"
MANIFEST_CSV="${MANIFEST_CSV:-tree_model/data/tree_fwc_fim_rescue_olci_manifest.csv}"
RESCUE_MAX_DAYS="${RESCUE_MAX_DAYS:-14}"
CANDIDATES_PER_EVENT="${CANDIDATES_PER_EVENT:-4}"

if [[ "${MAKE_MANIFEST}" == "1" ]]; then
  "${PYTHON_BIN}" tree_model/make_tree_rescue_manifest.py \
    --out-csv "${MANIFEST_CSV}" \
    --max-days "${RESCUE_MAX_DAYS}" \
    --candidates-per-event "${CANDIDATES_PER_EVENT}"
fi

"${PYTHON_BIN}" tree_model/split_manifest_by_product.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${SHARD_DIR}" \
  --shard-count "${SHARDS}"

pids=()
for shard in $(seq 1 "${SHARDS}"); do
  shard_tag="$(printf "%02d_of_%02d" "${shard}" "${SHARDS}")"
  shard_manifest="${SHARD_DIR}/tree_rescue_manifest_${shard_tag}.csv"
  out_csv="tree_model/data/tree_rescue_training_table_${shard_tag}.csv"
  log_csv="tree_model/data/tree_rescue_completed_products_${shard_tag}.csv"
  failed_csv="tree_model/data/tree_rescue_failed_products_${shard_tag}.csv"
  run_log="tree_model/data/tree_rescue_run_${shard_tag}.log"

  retry_arg=()
  if [[ "${RETRY_FAILED}" == "1" ]]; then
    retry_arg=(--retry-failed)
  fi

  echo "Starting shard ${shard_tag}; log: ${run_log}"
  "${PYTHON_BIN}" tree_model/run_tree_feature_pipeline.py \
    --manifest-csv "${shard_manifest}" \
    --products-dir "${PRODUCTS_DIR}" \
    --out-csv "${out_csv}" \
    --log-csv "${log_csv}" \
    --failed-csv "${failed_csv}" \
    --skip-rescued-events \
    --rescue-valid-column valid_fraction_5x5 \
    --rescue-min-valid-fraction 0.5 \
    "${retry_arg[@]}" \
    "$@" > "${run_log}" 2>&1 &
  pids+=("$!")
done

echo "Started ${#pids[@]} shard processes: ${pids[*]}"
echo "Watch progress with: tail -f tree_model/data/tree_rescue_run_01_of_$(printf "%02d" "${SHARDS}").log"

failures=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failures=$((failures + 1))
  fi
done

if [[ "${failures}" -gt 0 ]]; then
  echo "${failures} shard process(es) failed"
  exit 1
fi

echo "All rescue shards finished."
