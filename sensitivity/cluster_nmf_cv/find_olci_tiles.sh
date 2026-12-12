#!/bin/bash
# Look for the raw OLCI tiles (or the Sentinel-3 products they were cut from) anywhere we can read on Morrill.
# Run on the login node:  bash find_olci_tiles.sh 2>/dev/null | tee find_olci_tiles.txt
# The tiles were written by satellite/extract_tiles.py to <repo>/satellite/granite_data/tiles/YYYY/MM/tile_S3*.npz
# (Mac copies were split over "tiles", "tiles 2", "tiles 3", "tiles 4"); products to granite_data/products/*.SEN3.
EXAMPLE="tile_S3A_20160726T152850_02352_02352.npz"
for root in /scratch/morrill/users/hmp278 /work/morrill/hmp278 /work/morrill /home/hmp278 /scratch/morrill/users; do
  [ -d "$root" ] || continue
  echo "== searching $root"
  timeout 600 find "$root" -maxdepth 9 \( -name "$EXAMPLE" -o -type d -name "granite_data" -o -type d -name "tiles*" -path "*granite*" \
       -o -name "*.SEN3" -prune -o -name "*tiles*.tar*" -o -name "*granite_data*.tar*" \) -print 2>/dev/null | head -50
done
echo "== any tile_S3*.npz under hmp278 scratch (count)"
timeout 600 find /scratch/morrill/users/hmp278 -name "tile_S3*.npz" 2>/dev/null | head -3
timeout 600 find /scratch/morrill/users/hmp278 -name "tile_S3*.npz" 2>/dev/null | wc -l
echo "== git clones of multimodal_eDNA"
timeout 300 find /scratch/morrill/users/hmp278 -maxdepth 3 -type d -name ".git" 2>/dev/null | while read g; do
  d=$(dirname "$g"); url=$(git -C "$d" remote get-url origin 2>/dev/null); echo "$d  $url"; done
