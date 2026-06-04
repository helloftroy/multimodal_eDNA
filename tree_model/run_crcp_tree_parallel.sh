#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python}"
SHARDS="${SHARDS:-4}"
SHARDS_PAD="$(printf "%02d" "${SHARDS}")"
MAKE_MANIFEST="${MAKE_MANIFEST:-1}"
RETRY_FAILED="${RETRY_FAILED:-0}"
PRODUCTS_DIR="${PRODUCTS_DIR:-tree_model/products}"
MANIFEST_CSV="${MANIFEST_CSV:-tree_model/data/crcp_tree_olci_manifest.csv}"
SHARD_DIR="${SHARD_DIR:-tree_model/data/crcp_shards}"
OUT_PREFIX="${OUT_PREFIX:-tree_model/data/crcp_tree_training_table}"
COMBINED_CSV="${COMBINED_CSV:-tree_model/data/crcp_tree_training_table.csv}"

if [[ "${MAKE_MANIFEST}" == "1" ]]; then
  "${PYTHON_BIN}" tree_model/make_crcp_tree_manifest.py \
    --out-csv "${MANIFEST_CSV}" \
    --max-days "${MAX_DAYS:-3}"
fi

"${PYTHON_BIN}" tree_model/split_manifest_by_product.py \
  --manifest-csv "${MANIFEST_CSV}" \
  --out-dir "${SHARD_DIR}" \
  --shard-count "${SHARDS}" \
  --prefix crcp_tree_manifest

pids=()
for shard in $(seq 1 "${SHARDS}"); do
  shard_tag="$(printf "%02d_of_%02d" "${shard}" "${SHARDS}")"
  shard_manifest="${SHARD_DIR}/crcp_tree_manifest_${shard_tag}.csv"
  out_csv="${OUT_PREFIX}_${shard_tag}.csv"
  log_csv="tree_model/data/crcp_tree_completed_products_${shard_tag}.csv"
  failed_csv="tree_model/data/crcp_tree_failed_products_${shard_tag}.csv"
  run_log="tree_model/data/crcp_tree_run_${shard_tag}.log"

  retry_arg=()
  if [[ "${RETRY_FAILED}" == "1" ]]; then
    retry_arg=(--retry-failed)
  fi

  echo "Starting CRCP shard ${shard_tag}; log: ${run_log}"
  "${PYTHON_BIN}" tree_model/run_tree_feature_pipeline.py \
    --manifest-csv "${shard_manifest}" \
    --products-dir "${PRODUCTS_DIR}" \
    --out-csv "${out_csv}" \
    --log-csv "${log_csv}" \
    --failed-csv "${failed_csv}" \
    --download-retries "${DOWNLOAD_RETRIES:-8}" \
    --retry-sleep "${RETRY_SLEEP:-120}" \
    "${retry_arg[@]}" \
    "$@" > "${run_log}" 2>&1 &
  pids+=("$!")
done

echo "Started ${#pids[@]} CRCP shard processes: ${pids[*]}"
echo "Watch progress with: tail -f tree_model/data/crcp_tree_run_01_of_${SHARDS_PAD}.log"

failures=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failures=$((failures + 1))
  fi
done

if [[ "${failures}" -gt 0 ]]; then
  echo "${failures} CRCP shard process(es) failed"
  exit 1
fi

"${PYTHON_BIN}" tree_model/combine_training_tables.py \
  --input-glob "${OUT_PREFIX}_*_of_${SHARDS_PAD}.csv" \
  --out-csv "${COMBINED_CSV}"

echo "All CRCP shards finished. Combined table: ${COMBINED_CSV}"
