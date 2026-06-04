#!/usr/bin/env bash
set -euo pipefail

# Download and tile Sentinel-3 pairs in small batches for the CRCP reef fish area.
#
# Defaults are intentionally conservative for scratch space:
#   BATCH_SIZE=1 downloads one OLCI/SST pair, extracts tiles, then deletes zips.
#
# You can speed this up if scratch has room:
#   BATCH_SIZE=2 ./run_crcp_tile_download.sh
#
# If you need to regenerate the Copernicus catalogue for this CRCP bbox first:
#   RUN_SEARCH=1 ./run_crcp_tile_download.sh

cd "$(dirname "$0")"

BATCH_SIZE="${BATCH_SIZE:-1}"
MIN_VALID="${MIN_VALID:-0.8}"
RUN_SEARCH="${RUN_SEARCH:-0}"
START_OLCI="${START_OLCI:-0}"
STOP_OLCI="${STOP_OLCI:-0}"
MAX_BATCHES="${MAX_BATCHES:-0}"
DOWNLOAD_RETRIES="${DOWNLOAD_RETRIES:-6}"
DOWNLOAD_TIMEOUT="${DOWNLOAD_TIMEOUT:-1800}"
RETRY_SLEEP="${RETRY_SLEEP:-30}"

BBOX_WEST="-83.2"
BBOX_EAST="-79.9"
BBOX_SOUTH="24.4"
BBOX_NORTH="27.2"

if [ "${RUN_SEARCH}" = "1" ]; then
  echo "Regenerating Copernicus catalogue for CRCP bbox..."
  python3 search_products.py \
    --bbox-west "${BBOX_WEST}" \
    --bbox-east "${BBOX_EAST}" \
    --bbox-south "${BBOX_SOUTH}" \
    --bbox-north "${BBOX_NORTH}"
  python3 pair_products.py
  echo
fi

python3 - <<'PY'
import csv
from pathlib import Path

catalogue = Path("granite_data/catalogue.csv")
if not catalogue.exists():
    raise SystemExit(
        "Missing granite_data/catalogue.csv. Run with RUN_SEARCH=1 first, "
        "or copy an existing paired catalogue into place."
    )

with catalogue.open(newline="") as f:
    reader = csv.DictReader(f)
    first = next(reader, None)

if not first:
    raise SystemExit("granite_data/catalogue.csv is empty.")

needed = {
    "bbox_west": "-83.2",
    "bbox_south": "24.4",
    "bbox_east": "-79.9",
    "bbox_north": "27.2",
}
for key, expected in needed.items():
    observed = str(first.get(key, ""))
    if observed and abs(float(observed) - float(expected)) > 1e-6:
        print(
            "WARNING: catalogue bbox does not match CRCP bbox. "
            "Consider rerunning with RUN_SEARCH=1."
        )
        print(f"  {key}: observed {observed}, expected {expected}")
        break
PY

TOTAL_OLCI="$(python3 - <<'PY'
import csv
from pathlib import Path

catalogue = Path("granite_data/catalogue.csv")
with catalogue.open(newline="") as f:
    rows = list(csv.DictReader(f))

if rows and "download" in rows[0]:
    rows = [r for r in rows if r.get("download", "").lower() == "yes"]

print(sum(1 for r in rows if r.get("product_type") == "OL_2_WFR"))
PY
)"

echo "CRCP satellite tiling run"
echo "  OLCI pairs to process: ${TOTAL_OLCI}"
echo "  Batch size: ${BATCH_SIZE}"
echo "  Start OLCI offset: ${START_OLCI}"
if [ "${STOP_OLCI}" != "0" ]; then
  echo "  Stop OLCI offset: ${STOP_OLCI}"
fi
if [ "${MAX_BATCHES}" != "0" ]; then
  echo "  Max batches this run: ${MAX_BATCHES}"
fi
echo "  Loop env: BATCH_SIZE=${BATCH_SIZE}, START_OLCI=${START_OLCI}, STOP_OLCI=${STOP_OLCI}, MAX_BATCHES=${MAX_BATCHES}"
echo "  BBox: lon ${BBOX_WEST} to ${BBOX_EAST}, lat ${BBOX_SOUTH} to ${BBOX_NORTH}"
echo "  Min valid ocean fraction: ${MIN_VALID}"
echo "  Download retries: ${DOWNLOAD_RETRIES}"
echo "  Download timeout seconds: ${DOWNLOAD_TIMEOUT}"
echo

BATCHES_DONE=0
START="${START_OLCI}"
RUN_STOP="${TOTAL_OLCI}"
if [ "${STOP_OLCI}" != "0" ] && [ "${STOP_OLCI}" -lt "${RUN_STOP}" ]; then
  RUN_STOP="${STOP_OLCI}"
fi

while [ "${START}" -lt "${RUN_STOP}" ]; do
  if [ "${MAX_BATCHES}" != "0" ] && [ "${BATCHES_DONE}" -ge "${MAX_BATCHES}" ]; then
    echo "Reached MAX_BATCHES=${MAX_BATCHES}; stopping early."
    break
  fi

  END=$((START + BATCH_SIZE))
  if [ "${END}" -gt "${RUN_STOP}" ]; then
    END="${RUN_STOP}"
  fi

  echo "============================================================"
  echo "Batch OLCI $((START + 1))-${END} of ${TOTAL_OLCI}"
  echo "============================================================"

  python3 download_products.py \
    --olci-start "${START}" \
    --limit-olci-pairs "${BATCH_SIZE}" \
    --download-retries "${DOWNLOAD_RETRIES}" \
    --retry-sleep "${RETRY_SLEEP}" \
    --timeout "${DOWNLOAD_TIMEOUT}"

  python3 extract_tiles.py \
    --olci-start "${START}" \
    --limit "${BATCH_SIZE}" \
    --bbox-west "${BBOX_WEST}" \
    --bbox-east "${BBOX_EAST}" \
    --bbox-south "${BBOX_SOUTH}" \
    --bbox-north "${BBOX_NORTH}" \
    --min-valid "${MIN_VALID}"

  START="${END}"
  BATCHES_DONE=$((BATCHES_DONE + 1))
  echo "Completed ${START}/${TOTAL_OLCI} OLCI pairs; $((TOTAL_OLCI - START)) to go."
  echo "Next START=${START}; RUN_STOP=${RUN_STOP}; batches completed this run=${BATCHES_DONE}."
  echo
done

echo "Done. Tiles are in satellite/granite_data/tiles."
