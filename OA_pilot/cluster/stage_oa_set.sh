#!/bin/bash
# Copy the OA pilot's site/sample manifests into the biogoship_granite_kegg clone as the
# external set 'oa_gomecc', so that repo's own scripts tile and embed it unchanged:
#   cluster/external_tiles.sbatch  (service: scene search -> fixed tiles -> OSTIA SST fill)
#   cluster/external_embed.sbatch  (gpu-a100: Granite embeddings of the OSTIA-filled tiles)
# Same pipeline and settings as the FAIRe GOMECC-4 embeddings this pilot reuses.
#
#   bash OA_pilot/cluster/stage_oa_set.sh            # from the multimodal_eDNA clone
#   BGS_ROOT=/other/path bash OA_pilot/cluster/stage_oa_set.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BGS_ROOT="${BGS_ROOT:-/scratch/morrill/users/${USER}/biogoship_granite_kegg}"
if [ ! -f "${BGS_ROOT}/cluster/external_tiles.sbatch" ]; then
  echo "biogoship_granite_kegg not found at ${BGS_ROOT}; set BGS_ROOT." >&2
  exit 1
fi
DEST="${BGS_ROOT}/data/external/oa_gomecc/manifests"
mkdir -p "${DEST}"
cp -v "${HERE}/manifests/oa_gomecc/biogoship_sites.csv" "${HERE}/manifests/oa_gomecc/biogoship_samples.csv" "${DEST}/"
echo "Sites: $(($(wc -l < "${DEST}/biogoship_sites.csv") - 1))"
cat <<EOF

Staged. Now submit, from the biogoship repo root:
  cd ${BGS_ROOT}
  jid=\$(sbatch --parsable --account=191001-364393 --export=ALL,SETS=oa_gomecc cluster/external_tiles.sbatch)
  sbatch --account=191001-364393 --dependency=afterok:\${jid} --export=ALL,SETS=oa_gomecc cluster/external_embed.sbatch
EOF
