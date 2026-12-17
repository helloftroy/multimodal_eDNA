#!/bin/bash
# Download the NCEI OCADS GOMECC-3 (2017) and GOMECC-4 (2021) files into OA_pilot/data/raw/.
# GOMECC-1 (0083633, 2007) and GOMECC-2 (0157619, 2012) predate Sentinel-3 and are not used.
set -euo pipefail
RAW="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw"
B=https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data
mkdir -p "${RAW}/gomecc4_0286818" "${RAW}/gomecc3_0188978"
for f in 33RO20210913_GOMECC_4_UW_surface_data.xlsx 33RO20210913_BG9GU211S.xml; do
  curl -sfL -o "${RAW}/gomecc4_0286818/${f}" "${B}/0286818/${f}"
done
for f in 33RO20170718_GLODAP.csv 33RO20170718_GOMECC_3_Metadata.xlsx 33RO20170718_GOMECC_3_data_underway.xlsx G01_GOMECC3R.xlsx; do
  curl -sfL -o "${RAW}/gomecc3_0188978/${f}" "${B}/0188978/${f}"
done
ls -l "${RAW}"/*/
