# OA pilot: can satellite foundation-model embeddings predict surface ocean acidification?

Status as of 2026-12-17: **data assembled, tile manifests written; satellite tiles and embeddings
pending on the morrill cluster.** No prediction results yet.

## Question

Can embeddings from IBM's Granite Geospatial Ocean model, run on Sentinel-3 ocean-colour and
sea-surface-temperature tiles, predict surface carbonate chemistry: total alkalinity (TA),
dissolved inorganic carbon (DIC), pH, fCO2, and aragonite saturation (Omega_ar)? This is a short
pilot to see whether there is any signal before investing more.

## Data

NOAA Ocean Carbon and Acidification Data System (OCADS), Gulf of Mexico and East Coast Carbon
cruises (GOMECC), R/V Ronald H. Brown.

| Cruise | NCEI accession | Dates | Used | Samples |
|---|---|---|---|---|
| GOMECC-4 | [0286818](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0286818/) | 2021-09-13 to 2021-10-21 | yes | 126 underway + 138 CTD surface bottles |
| GOMECC-3 | [0188978](https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0188978/) | 2017-07-18 to 2017-08-20 | yes | 154 underway + 107 CTD stations (shallowest bottle, <= 10 m) |
| GOMECC-2 | 0157619 | 2012-07-21 to 08-13 | no | before Sentinel-3 (launched 2016) |
| GOMECC-1 | 0083633 | 2007-07-10 to 08-04 | no | before Sentinel-3 |

Cruise listing: [OCADS NACP East / GOMECC](https://www.ncei.noaa.gov/access/ocean-carbon-acidification-data-system/oceans/Coastal/NACP_East.html).

- **Total: 525 surface samples**, 18.8-30.1 N, 97.7-79.2 W. Despite the "East Coast" name, both
  usable cruises stayed in the Gulf of Mexico and Florida Straits; this is a Gulf set.
- Values kept only with WOCE quality flag 2 (good) or 6 (mean of replicates). Without flag 6,
  GOMECC-4 underway pH dropped to 15/126 and CTD DIC to about 20 per cruise.
- pH is as measured: total scale at about 25 C. fCO2/pCO2 is at 20 C. Neither is in situ; in-situ
  pH and Omega_ar will be computed with PyCO2SYS.

Non-missing values per target (after flags):

| Cruise | Type | n | TA | DIC | pH | fCO2 |
|---|---|---|---|---|---|---|
| GOMECC-3 | CTD | 107 | 100 | 104 | 104 | 99 |
| GOMECC-3 | UW | 154 | 153 | 152 | 140 | 144 |
| GOMECC-4 | CTD | 138 | 131 | 132 | 119 | 125 |
| GOMECC-4 | UW | 126 | 104 | 126 | 120 | 126 |

## Reusing existing satellite tiles and embeddings

Downloads are slow, so existing projects were checked first.

| Source | Gulf of Mexico, 2017 or 2021? | Decision |
|---|---|---|
| biogoship_granite_kegg, FAIRe set (`data/faire/embeddings_sst_l4/`) | **yes:** 53 GOMECC-4 eDNA stations (`site_OA_GOMECC4_2021_*`), 204 fixed + 193 advected tiles within +/-3 days, OSTIA-filled SST (the project's standard setting) | **reused:** 55 OA samples (CTD surface bottles) match 52 of these stations at 0 km and < 6 h (`data/reuse_faire_matches.csv`) |
| biogoship_granite_kegg, Bio-GO-SHIP and external sets (Tara, EMO BON, JGI, seasonal and ocean reference) | no | n/a |
| multimodal_eDNA grid tiles (`eDNA_processing/edna_granite_tile_index.csv`, 574k tiles) | partly: 23.8-28.5 N, 85-79.9 W; has Sep-Oct 2021, not Jul-Aug 2017 | not reused: cut by a different tiler, and only eDNA-matched tiles were embedded; mixing the two tilers would confound the test |

**New tiles needed: 470 samples at 470 sites, 70 sampling days** (GOMECC-3: 107 CTD + 154 UW;
GOMECC-4: 83 CTD + 126 UW).

## Tile and embedding pipeline

The new sites go through biogoship_granite_kegg's external-set jobs unchanged, with the same
settings as the reused FAIRe embeddings:

- Sentinel-3 OLCI scene search within +/-3 days of each sample.
- 42x42-pixel tiles at the sampling position only (no back-tracked tiles), at least 80% clear
  ocean pixels.
- SLSTR SST channel, with gaps filled from OSTIA.
- Granite encoder, mean-pooled to 512 dimensions.

Commands to run on morrill:

```bash
cd /scratch/morrill/users/hmp278/multimodal_eDNA
git fetch origin && git checkout origin/revision-sensitivity -- OA_pilot
bash OA_pilot/cluster/stage_oa_set.sh
cd /scratch/morrill/users/hmp278/biogoship_granite_kegg
jid=$(sbatch --parsable --account=191001-364393 --export=ALL,SETS=oa_gomecc cluster/external_tiles.sbatch)
sbatch --account=191001-364393 --dependency=afterok:${jid} --export=ALL,SETS=oa_gomecc cluster/external_embed.sbatch
```

The commands to copy the results back are in [README.md](README.md).

## Planned test

- **Targets:** TA, DIC, pH (25 C), fCO2 (20 C); then in-situ pH and Omega_ar (PyCO2SYS).
- **Features:**
  1. Granite embedding of the closest-in-time fixed-position tile
  2. Raw band means of the same tile (does Granite add anything over the raw bands?)
  3. In-situ temperature and salinity (best-case reference; TA in particular tracks salinity)
  4. Latitude, longitude and day of year
- **Models:** CatBoost and ridge.
- **Validation:**
  - Cross-validation that holds out whole sampling days, because neighbouring underway samples are
    not independent.
  - Cross-cruise transfer: train on 2017, test on 2021, and the reverse.

## Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-12-17 | Use GOMECC-3 and GOMECC-4 only | the earlier cruises predate Sentinel-3 |
| 2026-12-17 | Accept WOCE flags 2 and 6 | flag 6 (mean of replicates) is good data and holds most GOMECC-4 pH and DIC values |
| 2026-12-17 | GOMECC-3 CTD: shallowest bottle per station, <= 10 m | surface comparable to the satellite; 107 of 107 stations pass |
| 2026-12-17 | Reuse the FAIRe GOMECC-4 embeddings; don't reuse multimodal_eDNA grid tiles | same pipeline as the new run vs. a different tiler |
| 2026-12-17 | Fixed-position tiles only for the new sites | matches the external-set pipeline; enough for a first look |
| 2026-12-17 | Scripts live in the multimodal_eDNA repo (`OA_pilot/`) for now | short pilot; no new repo |

## Possible extensions

- East Coast: the ECOA-2 (2018) and ECOA-3 (2022) cruises are in the Sentinel-3 era and could be
  added the same way.
- Back-tracked tiles (advected position), as in the eDNA work.

## Results

None yet; this section will be filled in when the embeddings come back.

## Files

| Path | Contents |
|---|---|
| `scripts/fetch_oa_data.sh` | download the NCEI files into `data/raw/` |
| `scripts/build_oa_table.py` | -> `data/oa_surface.csv` (525 samples, unified columns) |
| `scripts/make_oa_manifest.py` | -> `data/reuse_faire_matches.csv`, `cluster/manifests/oa_gomecc/` |
| `cluster/stage_oa_set.sh` | copies the manifests into the biogoship repo as the external set `oa_gomecc` |
| `README.md` | step-by-step how-to and the commands to copy results back |
