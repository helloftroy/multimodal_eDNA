# OA pilot: can Granite embeddings predict surface ocean acidification variables?

Short pilot that lives in the multimodal_eDNA repo for now. Plans, decisions and results: [OA_pilot.md](OA_pilot.md). Data: NOAA OCADS Gulf of Mexico and East Coast
Carbon cruises (GOMECC), surface underway (UW) and shallowest-CTD-bottle samples.

| Cruise | Accession | Dates | Used? |
|---|---|---|---|
| GOMECC-4 | [0286818](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0286818/) | 2021-09-13 to 10-21 | yes: 126 UW + 138 CTD surface |
| GOMECC-3 | [0188978](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0188978/) | 2017-07-18 to 08-20 | yes: 154 UW + 107 CTD stations, shallowest bottle <= 10 m |
| GOMECC-2 | 0157619 | 2012 | no: before Sentinel-3 (2016) |
| GOMECC-1 | 0083633 | 2007 | no: before Sentinel-3 |

All four cruises stay south of ~30 N (Gulf of Mexico, Florida Straits), so this is a Gulf set.
Listing: [NACP East / GOMECC](https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/oceans/Coastal/NACP_East.html).

## Steps

| Step | Where | Command | Output |
|---|---|---|---|
| 1 | Mac | `bash OA_pilot/scripts/fetch_oa_data.sh` | `data/raw/` (gitignored) |
| 2 | Mac | `python OA_pilot/scripts/build_oa_table.py` | `data/oa_surface.csv`, 525 samples |
| 3 | Mac | `python OA_pilot/scripts/make_oa_manifest.py --bgs-root ../biogoship_granite_kegg` | `data/reuse_faire_matches.csv`, `cluster/manifests/oa_gomecc/` |
| 4 | morrill | stage + tile + embed (below) | `biogoship_granite_kegg/data/external/oa_gomecc/embeddings_sst_l4/` |
| 5 | Mac | CatBoost / ridge test (to write once embeddings are back) | |

Quality flags: values kept only with WOCE flag 2 (good) or 6 (mean of replicates). pH is total scale at
~25 C, fCO2/pCO2 at 20 C (as measured, not in situ); in-situ pH and aragonite saturation to be
computed with PyCO2SYS in a scratch venv (never pip install into miniforge base).

## Embeddings that already exist (checked 2026-12-17)

- **Reused:** biogoship_granite_kegg's FAIRe set already has 53 GOMECC-4 eDNA stations
  (`site_OA_GOMECC4_2021_*`) with fixed + advected Granite embeddings, OSTIA-filled SST
  (`data/faire/embeddings_sst_l4/`, the project standard). 55 OA samples (CTD surface bottles) match
  52 of them at 0 km and < 6 h: `data/reuse_faire_matches.csv`.
- Bio-GO-SHIP and the other external sets: nothing in the Gulf in 2017 or 2021.
- multimodal_eDNA grid tiles (574k, 23.8-28.5 N, 85-79.9 W): have Sep-Oct 2021 but not Jul-Aug 2017, are cut
  by a different extractor and were embedded only where eDNA samples were. Not reused, so every OA
  sample goes through one pipeline.
- The other 470 samples (470 sites, 70 sampling days) need new tiles: `cluster/manifests/oa_gomecc/`.

## Cluster run (morrill)

Uses biogoship_granite_kegg's external-set scripts unchanged (scene search +/-3 days, fixed-position
tiles, min valid 0.8, OSTIA SST fill, Granite embedding), the same settings as the reused FAIRe tiles.

```bash
# 1. get OA_pilot into the multimodal_eDNA clone (works on any checked-out branch)
cd /scratch/morrill/users/hmp278/multimodal_eDNA
git fetch origin && git checkout origin/revision-sensitivity -- OA_pilot
# 2. copy the manifests into biogoship_granite_kegg/data/external/oa_gomecc/manifests/
bash OA_pilot/cluster/stage_oa_set.sh
# 3. tiles (service, internet) then embeddings (gpu-a100)
cd /scratch/morrill/users/hmp278/biogoship_granite_kegg
jid=$(sbatch --parsable --account=191001-364393 --export=ALL,SETS=oa_gomecc cluster/external_tiles.sbatch)
sbatch --account=191001-364393 --dependency=afterok:${jid} --export=ALL,SETS=oa_gomecc cluster/external_embed.sbatch
```

Both jobs are resumable (re-submit after a stop). Logs: `biogoship_granite_kegg/logs/bgs_ext_tiles_<id>.out`,
`bgs_ext_embed_<id>.out`.

Bring back (on the cluster, then scp from the Mac):

```bash
cd /scratch/morrill/users/hmp278/biogoship_granite_kegg
tar czf oa_gomecc_embeddings.tgz data/external/oa_gomecc/embeddings_sst_l4 \
  data/external/oa_gomecc/manifests data/external/oa_gomecc/sst_l4_log.csv data/external/oa_gomecc/tile_log.csv
# on the Mac:
scp hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/biogoship_granite_kegg/oa_gomecc_embeddings.tgz \
  ~/multimodal_seusmbol/OA_pilot/data/
```

## Plan for the test (step 5)

- Targets: TA, DIC, pH (25 C), fCO2 (20 C), then in-situ pH and Omega_aragonite.
- Features: Granite embedding of the best (closest-in-time) fixed tile; baselines: tile band means
  (`tile_raw_features.csv`), in-situ T and S (upper reference), lat/lon/day-of-year.
- Validation: grouped CV by sampling day (neighbouring UW samples are not independent), plus
  cross-cruise transfer (2017 -> 2021 and back).
