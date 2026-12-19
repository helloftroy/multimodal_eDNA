# OA pilot: can satellite foundation-model embeddings predict surface ocean acidification?

Status as of 2026-12-19: **Granite and ocean_ecology_foundation_model (OEFM) both tested** on the
same samples; see [Results](#results) (R3-R4 Granite, R5-R6 OEFM).

**Short answer:**
- *Within a cruise:* weakly predictable. With whole sampling days held out, Granite explains about
  20-27% of the variance in TA, DIC, in-situ pH and fCO2 (CatBoost R^2 0.18-0.27, Spearman
  0.42-0.51). That is about half of what in-situ temperature and salinity give, and better than
  the raw satellite bands for TA and DIC.
- *Aragonite saturation (Omega_ar):* not predictable in R^2 terms by any feature set.
- *Across years:* nothing transfers between the 2017 and 2021 cruises.
- *OEFM vs Granite (R6), on 476 shared samples:*
  - OEFM is better for TA and DIC: R^2 0.25-0.37 vs 0.03-0.25. The bootstrap supports it for TA
    (both models) and for DIC (ridge).
  - It is about equal for pH, fCO2 and Omega_ar, and much worse for temperature (it has no SST
    input).
  - Across years it avoids Granite's large failures but gains little skill.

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
| 2026-12-17 | Drop 14 reused FAIRe samples whose raw-band SST is missing (best-tile run) | every feature set scored on the same rows |
| 2026-12-17 | Report Spearman with R^2 | R^2 at n ~ 500 swings on a few low-salinity samples |
| 2026-12-19 | OEFM vs Granite scored on the same 476 samples, plus a paired day-block bootstrap | the R^2 swings with sample set, so only paired comparisons are trusted |
| 2026-12-19 | OEFM variants with ridge only | CatBoost on 10 sets x 512-1,024 dims was > 30 min on the laptop; threads now capped at 4 |
| 2026-12-19 | Use the ridge in-situ T, S as the ceiling | the CatBoost version jumps with the sample set (TA 0.11 to 0.47) |
| 2026-12-17 | Scripts live in the multimodal_eDNA repo (`OA_pilot/`) for now | short pilot; no new repo |

## Possible extensions

- East Coast: the ECOA-2 (2018) and ECOA-3 (2022) cruises are in the Sentinel-3 era and could be
  added the same way.
- Back-tracked tiles (advected position), as in the eDNA work.

## Results

### R1. Cluster run: tiles and embeddings (2026-12-17)

- Tiling job `bgs_ext_tiles_99716`, embedding job `bgs_ext_embed_99717`.
- Search: all 470 new sites had at least one candidate OLCI scene within +/-3 days; 118 unique
  scenes (41 GB if downloaded whole; downloaded as individual band files); 112 paired with SLSTR SST.
- Tile outcome per site: **442 ok**, 20 all cloudy, 8 cloudy or outside the scene.
- **1,234 tiles**: 443 for GOMECC-3, 791 for GOMECC-4. Embedding took 8.9 s on one A100.
- SST: OSTIA fill used on tiles lacking SLSTR; afterwards 0 tiles had SST gaps.
  - Per-tile SLSTR - OSTIA offset (median): GOMECC-3 +0.22 K, GOMECC-4 -0.07 K.
  - Agreement on tiles with both: bias -0.07 K, RMSE 0.68 K.

### R2. Carbonate system in situ (PyCO2SYS 1.8.3, `scripts/add_carbonate.py`)

- 517 of 525 samples computed: 482 from TA + DIC, 31 DIC + pH, 4 TA + pH; 8 lacked an input pair
  or T/S.
- Means (SD):
  - in-situ pH 8.028 (0.040)
  - Omega_ar 3.889 (0.250)
  - Omega_ca 5.823 (0.381)
  - fCO2 in situ 425 (41) uatm
  - TA SD 48.3 umol/kg; DIC SD 37.4 umol/kg
- 90 samples have salinity < 34 (river-influenced, mostly the northern Gulf).

### R3. Predictability, closest-in-time tile (`scripts/oa_predictability.py`, `results/predictability.csv`)

Sample set:
- 483 samples (234 GOMECC-3, 249 GOMECC-4) on 70 sampling days.
- Median tile-to-sample gap: 12.4 h.
- Of the 525 samples, 28 had no clear tile and 14 were dropped. The 14 are reused FAIRe GOMECC-4
  samples whose raw-band table has no SST: the local FAIRe `tile_raw_features.csv` predates the OSTIA
  fill for OSTIA-only tiles. Their Granite embeddings are fine, but they were dropped so that every
  feature set is scored on the same rows.

Feature sets (details in [Planned test](#planned-test)):
- `granite`: 512-d embedding
- `raw`: per-band tile mean + std
- `sst`: tile SST mean + std
- `position`: lat, lon
- `granite_pos`: granite + position
- `insitu_ts`: in-situ temperature + salinity (reference)

Models: CatBoost (300 trees, depth 4, learning rate 0.05) and ridge (standardised, alpha by inner CV).

**Grouped 5-fold CV, whole sampling days held out. R^2 (CatBoost / ridge):**

| Target | granite | raw | sst | position | granite + position | in-situ T, S |
|---|---|---|---|---|---|---|
| TA | 0.20 / -0.11 | 0.06 / 0.10 | -0.05 / -0.04 | 0.12 / 0.18 | **0.37** / 0.09 | 0.14 / 0.39 |
| DIC | 0.24 / 0.08 | 0.06 / 0.00 | -0.22 / -0.06 | 0.37 / 0.22 | **0.44** / 0.25 | 0.43 / 0.52 |
| pH in situ | 0.27 / 0.21 | 0.21 / 0.04 | -0.23 / -0.04 | 0.20 / 0.09 | 0.26 / 0.21 | 0.35 / 0.53 |
| Omega_ar | 0.08 / -0.19 | 0.17 / -0.12 | -0.02 / 0.08 | -0.17 / -0.01 | 0.10 / -0.19 | -0.01 / 0.14 |
| fCO2 in situ | 0.18 / 0.13 | 0.12 / 0.10 | -0.22 / -0.03 | 0.11 / 0.07 | 0.17 / 0.14 | 0.12 / 0.43 |
| salinity (check) | 0.50 / 0.54 | 0.40 / 0.48 | -0.27 / -0.02 | 0.61 / 0.20 | 0.64 / 0.57 | (trivial) |
| temperature (check) | 0.58 / 0.55 | 0.63 / 0.59 | 0.56 / 0.57 | -0.24 / -0.03 | 0.59 / 0.55 | (trivial) |

**Same test, Spearman rho (CatBoost / ridge):**

| Target | granite | raw | position | granite + position | in-situ T, S |
|---|---|---|---|---|---|
| TA | 0.49 / 0.38 | 0.45 / 0.43 | 0.61 / 0.50 | 0.68 / 0.55 | 0.60 / 0.56 |
| DIC | 0.42 / 0.37 | 0.38 / 0.28 | 0.64 / 0.57 | 0.65 / 0.58 | 0.65 / 0.52 |
| pH in situ | 0.51 / 0.47 | 0.32 / 0.37 | 0.27 / 0.29 | 0.50 / 0.47 | 0.51 / 0.59 |
| Omega_ar | 0.47 / 0.34 | 0.38 / 0.36 | 0.35 / -0.08 | 0.51 / 0.35 | 0.57 / 0.55 |
| fCO2 in situ | 0.48 / 0.49 | 0.33 / 0.38 | 0.30 / 0.29 | 0.50 / 0.49 | 0.48 / 0.58 |

RMSE, CatBoost, granite (target SD in brackets):
- TA 43.0 (48.3) umol/kg
- DIC 32.7 (37.4) umol/kg
- pH 0.04 (0.040)
- Omega_ar 0.24 (0.25)
- fCO2 38.1 (40.8) uatm

**Cross-cruise transfer, R^2 (CatBoost / ridge).** Train on one cruise, test on the other:

| Target | granite 2017->2021 | granite 2021->2017 | in-situ T, S 2017->2021 | in-situ T, S 2021->2017 |
|---|---|---|---|---|
| TA | -0.13 / -0.93 | -0.58 / -0.16 | 0.63 / 0.51 | 0.36 / 0.21 |
| DIC | -0.55 / -1.06 | -0.14 / -0.16 | -0.59 / 0.31 | 0.32 / 0.31 |
| pH in situ | 0.06 / -0.14 | -0.74 / 0.16 | -0.52 / 0.36 | 0.17 / 0.59 |
| Omega_ar | 0.05 / -1.18 | -1.26 / -0.06 | -0.12 / 0.06 | -0.01 / 0.14 |
| fCO2 in situ | -0.12 / -0.18 | -2.23 / 0.10 | -0.91 / 0.21 | 0.14 / 0.47 |
| salinity | 0.28 / 0.04 | 0.19 / 0.32 | 0.86 / 1.00 | 0.56 / 1.00 |
| temperature | 0.27 / 0.00 | 0.14 / 0.21 | 0.92 / 1.00 | 0.78 / 1.00 |

Raw bands, SST alone, position and granite + position also fail to transfer: mostly R^2 < 0, and
`raw` with ridge reaches R^2 = -19 for Omega_ar (2021->2017). The full grid is in
`results/predictability.csv`.

**Reading:**
1. **The pipeline works.** Granite predicts temperature about as well as tile SST alone (R^2 0.58
   vs 0.56). It predicts salinity better than the raw bands (0.50-0.54 vs 0.40-0.48), so the
   embedding carries river-plume / CDOM information.
2. **There is real but weak signal within a cruise.** Granite (CatBoost) gives R^2 0.18-0.27 and
   rho 0.42-0.51 for TA, DIC, pH and fCO2:
   - above the raw bands for TA and DIC (R^2 0.06);
   - similar to the raw bands for pH (0.21);
   - about half the in-situ T/S reference (ridge R^2 0.39-0.53).
   RMSE is only 7-13% below the target SD, so this is ranking skill, not useful absolute accuracy.
3. **Part of the skill is geography.** Latitude and longitude alone give DIC R^2 0.37, and adding
   them to Granite gives the best TA (0.37) and DIC (0.44). The two cruises sampled the same
   transects, so position stands in for the climatological pattern.
4. **Omega_ar cannot be predicted in R^2 terms,** even from in-situ T/S (R^2 <= 0.17 for every set):
   its range is narrow (SD 0.25) apart from a few extreme values. Granite still ranks it
   (rho 0.47), similar to pH.
5. **Nothing satellite-based transfers between 2017 (Jul-Aug) and 2021 (Sep-Oct),** not even SST
   alone. In-situ T/S does transfer for TA. With only two cruises in different seasons, the CV
   skill above is within-campaign skill. It cannot yet be read as a retrieval that would work on a
   new year.

### R4. Sensitivity: mean over all valid tiles within +/-3 days (`results/predictability_mean.csv`)

- 496 samples (raw-band features averaged over the available tiles, so only 1 sample was dropped
  rather than 14).
- Granite, grouped-day CV, R^2 (CatBoost / ridge):
  - TA 0.23 / -0.08
  - DIC 0.26 / 0.07
  - pH 0.20 / 0.20
  - Omega_ar 0.04 / -0.05
  - fCO2 0.07 / 0.16
  - salinity 0.63 / 0.64 (up from 0.50 / 0.54)
  - temperature 0.61 / 0.56
- Granite Spearman (CatBoost / ridge): TA 0.49 / 0.38, DIC 0.51 / 0.37, pH 0.45 / 0.51,
  Omega_ar 0.45 / 0.38, fCO2 0.47 / 0.54.
- Granite + position (CatBoost): TA 0.35, DIC 0.40.
- Cross-cruise transfer still fails for every OA target: Granite R^2 between -1.31 and 0.13.
- **Fragility:** with these 13 extra samples, the in-situ T/S CatBoost reference for DIC fell from
  0.43 to -0.02 (ridge 0.52 -> 0.47). R^2 at n ~ 500 swings on a few extreme, mostly low-salinity,
  samples, so read it together with Spearman.
- Conclusion unchanged: averaging tiles helps salinity a little and the carbonate targets not at all.

### R5. Same test on ocean_ecology_foundation_model (requested 2026-12-17, done 2026-12-18)

ocean_ecology_foundation_model is a 4-sensor model, currently pretrained on Florida only; it beat
Granite on eDNA. Its imagery starts in 2018, so only GOMECC-4 qualifies.

The request is in `~/multimodal_seusmbol/OA_pilot_oefm_request.md`, with the points in
`OA_pilot_oefm_points.csv`, outside this repo:
- Tier 1: 71 GOMECC-4 samples inside its pilot regions (11 days), from existing imagery.
- Tier 2: the other 193 GOMECC-4 samples, if Gulf corridors can be added.
- Tier 3 (optional): GOMECC-3, which would need 2017 imagery.

Delivered beyond the request: the OEFM session downloaded and tiled the whole cruise track, both years
(`config/oa_gomecc.yaml`; 48 corridor boxes; 159.8 GB, 1,452 files; Ptolemy jobs O1 120542, O2 120543,
O3 120554). Files in `~/multimodal_seusmbol/eval_results/oa_pilot/` (outside this repo):
- Two runs, both 30,000 steps, arm A, one seed each:
  - `v3_A_s1`: pretrained on Florida only
  - `j5_A_s1`: Florida + Bio-GO-SHIP corridors; the run that beat Granite on eDNA
- Per run:
  - E1: 512-d, 3 x 3 cells
  - E1r2 / E1r5: pooled over wider radii
  - E3: 1,024-d
  - each in a causal window (30 days before the sample) and a retro window (around the sample)
- `oa_qc_<window>.csv`: per-sample QC and the raw Rrs (10 bands) at the point.
- **516 of 525 embedded:** GOMECC-3 253/261, GOMECC-4 263/264.
  - Missing: 7 cloudy (G3_UW_132-135, 139-141) and 2 outside the corridor tiles (G4_CTD_9124,
    G3_CTD_2).
- QC (causal, medians):
  - 30 days of history for every sample
  - 11 clear observations per sample (min 4, max 16)
  - last clear observation 0.8 d (2017) / 0.7 d (2021) before the sample
  - no physics inputs (both runs optical only), so no SST
- Sensors (observation count, causal):
  - GOMECC-3: VIIRS-SNPP 1,244, OLCI-A 798, MODIS 788
  - GOMECC-4: VIIRS-J1 746, VIIRS-SNPP 642, OLCI-B 524, OLCI-A 449, MODIS 422
- Most samples are outside OEFM's Florida training regions (`in_training_region` = 0 for most;
  108 are inside the pilot boxes).

### R6. OEFM vs Granite (`scripts/oa_predictability.py --extra ...`, `scripts/paired_bootstrap.py`)

Same protocol as R3: 5-fold CV with whole sampling days held out, CatBoost and ridge, and
cross-cruise transfer. New feature sets:
- `oefm_j5`, `oefm_v3`: E1 causal
- `oefm_raw`: OEFM's raw Rrs at the point (its own raw-input baseline)
- `oefm_j5_pos`: E1 + lat/lon

**A. Head-to-head on the 476 samples both models have** (`results/predictability_oefm_common.csv`;
GOMECC-3 228, GOMECC-4 248). CV R^2 (CatBoost / ridge):

| Target | Granite | OEFM j5 | OEFM v3 (Florida only) | Granite raw bands | OEFM raw Rrs | position | Granite + pos | OEFM j5 + pos | in-situ T, S |
|---|---|---|---|---|---|---|---|---|---|
| TA | 0.08 / -0.09 | 0.25 / 0.23 | **0.32** / 0.25 | 0.05 / -0.36 | 0.05 / -0.05 | 0.19 / 0.15 | 0.35 / 0.06 | **0.40** / 0.25 | 0.11 / 0.31 |
| DIC | 0.25 / 0.03 | 0.37 / 0.20 | 0.36 / 0.22 | 0.11 / -0.04 | 0.17 / -0.02 | 0.29 / 0.22 | 0.43 / 0.18 | **0.46** / 0.26 | 0.10 / 0.46 |
| pH in situ | 0.23 / 0.23 | 0.31 / 0.21 | 0.21 / 0.26 | 0.21 / -0.42 | 0.15 / 0.01 | 0.28 / 0.06 | 0.26 / 0.24 | 0.30 / 0.22 | 0.36 / 0.52 |
| Omega_ar | 0.06 / -0.08 | -0.00 / -0.09 | 0.05 / -0.02 | 0.16 / -0.39 | -0.08 / -0.04 | -0.09 / -0.02 | 0.12 / -0.10 | 0.01 / -0.09 | 0.03 / 0.16 |
| fCO2 in situ | 0.17 / 0.17 | 0.26 / 0.17 | 0.23 / 0.23 | 0.12 / -0.42 | 0.07 / 0.00 | 0.15 / 0.06 | 0.22 / 0.19 | 0.29 / 0.17 | 0.04 / 0.41 |
| salinity | 0.47 / 0.51 | 0.57 / 0.56 | 0.57 / 0.66 | 0.44 / 0.25 | 0.38 / 0.04 | 0.62 / 0.20 | 0.64 / 0.58 | 0.67 / 0.59 | (trivial) |
| temperature | 0.57 / 0.53 | 0.26 / 0.01 | 0.26 / 0.08 | 0.63 / 0.57 | 0.04 / 0.05 | -0.28 / -0.05 | 0.58 / 0.55 | 0.24 / 0.04 | (trivial) |

Spearman, CatBoost (Granite / OEFM j5 / OEFM v3):
- TA 0.53 / 0.54 / 0.58
- DIC 0.45 / 0.63 / 0.63
- pH 0.48 / 0.55 / 0.52
- Omega_ar 0.43 / 0.35 / 0.41
- fCO2 0.46 / 0.55 / 0.58
- salinity 0.58 / 0.67 / 0.67
- temperature 0.76 / 0.52 / 0.56

RMSE, CatBoost (Granite / OEFM j5 / OEFM j5 + pos):
- TA 46.4 / 41.9 / 37.4 umol/kg
- DIC 32.8 / 30.1 / 27.8 umol/kg
- pH 0.037 / 0.035 / 0.035
- fCO2 38.7 / 36.3 / 35.7 uatm

Note: Granite's TA score on these 476 samples (CatBoost 0.08) is below its 0.20 on the 483 samples
of R3. The only difference is 7 GOMECC-3 samples, which again shows how fragile R^2 is at this n.

**Paired day-block bootstrap** (2,000 resamples of the 70 days, out-of-fold predictions, no refit;
`results/bootstrap_*_oefm_common.csv`). R^2 difference OEFM j5 - Granite [95%], share of resamples
where OEFM is better:

| Target | CatBoost | ridge |
|---|---|---|
| TA | +0.17 [-0.01, +0.27], 0.97 | **+0.32 [+0.12, +0.63], 1.00** |
| DIC | +0.12 [-0.03, +0.31], 0.94 | **+0.17 [+0.02, +0.38], 0.99** |
| pH in situ | +0.08 [-0.12, +0.29], 0.77 | -0.02 [-0.18, +0.14], 0.41 |
| Omega_ar | -0.06 [-0.17, +0.09], 0.18 | -0.01 [-0.16, +0.27], 0.45 |
| fCO2 in situ | +0.10 [-0.00, +0.28], 0.97 | -0.00 [-0.13, +0.11], 0.50 |
| salinity | +0.10 [-0.04, +0.34], 0.91 | +0.05 [-0.12, +0.19], 0.77 |
| temperature | **-0.31 [-0.43, -0.18], 0.00** | **-0.52 [-0.82, -0.34], 0.00** |

Other pairs:
- *OEFM v3 (Florida only) - Granite:* TA +0.24 [+0.10, +0.40] CatBoost and +0.34 [+0.05, +0.64]
  ridge; DIC (ridge) +0.19 [+0.02, +0.41]; salinity (ridge) +0.14 [+0.00, +0.33].
- *OEFM j5 + pos - Granite + pos:* only TA (ridge) +0.19 [+0.00, +0.36] is clearly positive; Omega_ar
  (CatBoost) -0.11 [-0.18, +0.02].
- *OEFM j5 - its own raw Rrs:* DIC (CatBoost) +0.19 [+0.05, +0.40], fCO2 (CatBoost) +0.19
  [+0.02, +0.40], pH (ridge) +0.20 [+0.01, +0.38], salinity +0.19 to +0.53. So the model adds a
  lot over its own inputs.

**Cross-cruise transfer, same 476 samples.** R^2 (CatBoost / ridge):

| Target | Granite 2017->2021 | OEFM j5 2017->2021 | OEFM v3 2017->2021 | Granite 2021->2017 | OEFM j5 2021->2017 | OEFM v3 2021->2017 | position 2021->2017 | in-situ T, S 2021->2017 |
|---|---|---|---|---|---|---|---|---|
| TA | -0.17 / -0.95 | 0.27 / 0.02 | 0.14 / 0.02 | -0.56 / -0.14 | 0.02 / -0.01 | 0.15 / -0.06 | 0.06 / 0.08 | 0.36 / 0.21 |
| DIC | -0.59 / -1.06 | 0.12 / -0.09 | 0.16 / -0.24 | -0.13 / -0.21 | 0.14 / 0.01 | 0.16 / 0.02 | 0.20 / 0.14 | 0.32 / 0.32 |
| pH in situ | 0.02 / -0.12 | -0.04 / -0.10 | 0.14 / -0.16 | -0.63 / 0.17 | 0.24 / 0.26 | 0.19 / 0.21 | 0.25 / 0.08 | 0.17 / 0.59 |
| Omega_ar | 0.01 / -0.74 | -0.42 / -0.30 | 0.01 / -0.19 | -1.30 / -0.06 | -0.04 / -0.07 | -0.09 / -0.13 | -0.15 / -0.21 | 0.02 / 0.14 |
| fCO2 in situ | -0.10 / -0.17 | -0.04 / -0.09 | 0.00 / -0.13 | -2.11 / 0.10 | 0.09 / 0.12 | 0.08 / 0.11 | 0.15 / 0.04 | 0.14 / 0.47 |
| salinity | 0.26 / 0.08 | 0.24 / 0.28 | 0.53 / 0.22 | 0.20 / 0.33 | 0.47 / 0.60 | 0.43 / 0.62 | 0.58 / 0.26 | 0.59 / 1.00 |

2017->2021 for position and in-situ T, S (CatBoost / ridge): TA -0.26 / 0.19 and 0.65 / 0.51; DIC
-0.35 / 0.17 and -0.54 / 0.30. OEFM temperature transfer fails (-0.34 to -2.75), as expected with no
SST input.

**B. OEFM on all 516 of its samples, no Granite needed** (`results/predictability_oefm_all.csv`). CV
R^2 (CatBoost / ridge):

| Target | OEFM j5 | OEFM v3 | OEFM j5 + pos | OEFM raw Rrs | position | in-situ T, S |
|---|---|---|---|---|---|---|
| TA | 0.37 / 0.28 | 0.42 / 0.27 | 0.50 / 0.30 | 0.10 / 0.12 | 0.40 / 0.17 | 0.47 / 0.52 |
| DIC | 0.43 / 0.32 | 0.39 / 0.32 | 0.49 / 0.36 | 0.18 / 0.16 | 0.16 / 0.25 | 0.09 / 0.39 |
| pH in situ | 0.26 / 0.25 | 0.20 / 0.24 | 0.30 / 0.26 | 0.10 / -0.21 | 0.31 / 0.06 | 0.47 / 0.52 |
| Omega_ar | -0.03 / -0.00 | 0.07 / 0.02 | -0.02 / 0.00 | -0.15 / -0.06 | -0.01 / -0.04 | 0.32 / 0.23 |
| fCO2 in situ | 0.24 / 0.20 | 0.24 / 0.21 | 0.28 / 0.21 | 0.03 / -0.17 | 0.17 / 0.06 | 0.16 / 0.41 |
| salinity | 0.59 / 0.59 | 0.62 / 0.64 | 0.73 / 0.63 | 0.40 / 0.13 | 0.63 / 0.17 | (trivial) |
| temperature | 0.26 / -0.00 | 0.24 / 0.05 | 0.29 / 0.03 | 0.02 / 0.12 | -0.25 / -0.01 | (trivial) |

The CatBoost in-situ T, S reference jumps between sample sets (TA 0.11 on 476 vs 0.47 on 516; DIC
0.10 vs 0.09; R3: 0.14 / 0.43). The ridge reference is stable (TA 0.31-0.52, DIC 0.39-0.52), so use
ridge for the ceiling.

**C. OEFM variants on 516 samples, ridge only** (`results/predictability_oefm_variants_ridge.csv`). CV R^2:

| Target | j5 E1 causal | j5 retro | j5 r2 | j5 r5 | j5 E3 | v3 E1 causal | v3 retro | v3 r2 | v3 r5 | v3 E3 |
|---|---|---|---|---|---|---|---|---|---|---|
| TA | 0.28 | 0.33 | 0.20 | 0.22 | 0.30 | 0.27 | **0.36** | 0.26 | 0.31 | 0.32 |
| DIC | 0.32 | 0.32 | 0.30 | 0.26 | 0.39 | 0.32 | **0.42** | 0.32 | 0.34 | 0.40 |
| pH in situ | 0.25 | 0.29 | 0.25 | 0.29 | 0.21 | 0.24 | **0.33** | 0.25 | 0.26 | 0.25 |
| Omega_ar | -0.00 | 0.08 | 0.00 | -0.00 | -0.05 | 0.02 | **0.09** | 0.04 | 0.05 | 0.05 |
| fCO2 in situ | 0.20 | 0.20 | 0.20 | 0.23 | 0.20 | 0.21 | **0.25** | 0.21 | 0.23 | 0.22 |
| salinity | 0.59 | **0.68** | 0.60 | 0.64 | 0.55 | 0.64 | 0.67 | 0.63 | 0.66 | 0.61 |
| temperature | -0.00 | 0.04 | -0.02 | -0.02 | 0.21 | 0.05 | 0.10 | -0.00 | -0.02 | **0.27** |

- Retro (imagery around the sample, not only before it) helps a little: v3 retro is best on all
  five OA targets.
- E3 helps DIC and temperature.
- Wider pooling (r2, r5) does not help.
- Transfer with ridge stays at or below 0 for every variant: best TA 0.21 (j5 E3, 2017->2021);
  pH 0.22-0.25 (2021->2017).
- CatBoost for this comparison was stopped: the full grid with E3 would have run more than 30 min
  on the laptop.

**Reading:**
1. **For carbonate chemistry, OEFM beats Granite within a cruise for TA and DIC.**
   - TA: R^2 0.25-0.32 vs 0.08 (CatBoost), 0.23-0.25 vs -0.09 (ridge).
   - DIC: 0.36-0.37 vs 0.25 (CatBoost), 0.20-0.22 vs 0.03 (ridge).
   - The bootstrap intervals exclude 0 for TA (both runs, ridge; v3 also CatBoost) and for DIC
     (ridge).
   - pH, fCO2 and Omega_ar: about equal.
   This matches the eDNA result in direction.
2. **The two models carry different information.** OEFM has no SST input, so it is poor at
   temperature (R^2 0.26 vs Granite 0.57). It is better at salinity (0.57-0.66 vs 0.47-0.51), so its
   advantage for TA and DIC most likely comes through the salinity / river-plume signal (TA tracks
   salinity). Combining the two embeddings, or adding SST to OEFM, is the obvious next test.
3. **The model is doing work, not just its inputs.** OEFM's own raw Rrs at the point scores much
   lower (TA 0.05, DIC 0.17, pH 0.15).
4. **Training on Florida only (v3) is no handicap here**, even though most samples are outside
   Florida. v3 matches or beats j5 on TA, salinity and, with ridge, on pH / fCO2.
5. **Transfer between years: OEFM avoids Granite's large failures but gains little.**
   - CatBoost Granite reaches -0.6 to -2.1; OEFM stays within -0.4 to +0.3.
   - It does not beat position alone in 2021->2017.
   - Only in-situ T, S (ridge) transfers well: TA 0.21-0.51, DIC 0.30-0.32, pH 0.36-0.59.
6. **Adding position helps both models; with it, the gap closes.** OEFM j5 + pos vs Granite + pos:
   TA 0.40 vs 0.35, DIC 0.46 vs 0.43 (CatBoost); only ridge TA clearly differs.

### Verdict and next steps

**Is surface OA predictable from Granite at all?** (OEFM: see R6)
- *Within a campaign:* weakly. Rank correlation is about 0.45-0.5, R^2 about 0.2-0.25, roughly half
  of what in-situ T and S give, and above the raw bands for TA and DIC.
- *Across years:* no. Nothing satellite-based transfers between the two cruises; this pilot can't
  tell whether that is season, year or too few campaigns.

Updated after R6: OEFM is the better embedding for TA and DIC; Granite is better wherever
temperature matters. Options, in order of value:
0. Combine Granite (or tile SST) with OEFM, or use an OEFM run with physics/SST inputs. Score with
   CV and with 2021->2017 transfer, ridge as the main model.
1. More campaigns, so transfer can be tested properly: ECOA-2 (2018) and ECOA-3 (2022) on the East
   Coast, plus a time series such as a NOAA OA buoy (e.g. Gray's Reef, or the Gulf moorings).
2. Predict salinity and temperature from Granite, then TA and DIC from those through the regional
   TA-salinity relation. This targets the part that transfers in situ.
3. Back-tracked (advected) tiles, as in the eDNA work. The test showed SST/CDOM time mismatch
   matters: median gap 12 h, up to 3 days.

## Files

| Path | Contents |
|---|---|
| `scripts/fetch_oa_data.sh` | download the NCEI files into `data/raw/` |
| `scripts/build_oa_table.py` | -> `data/oa_surface.csv` (525 samples, unified columns) |
| `scripts/make_oa_manifest.py` | -> `data/reuse_faire_matches.csv`, `cluster/manifests/oa_gomecc/` |
| `scripts/add_carbonate.py` | in-situ pH, Omega, fCO2 with PyCO2SYS (scratch venv) -> `data/oa_surface_carb.csv` |
| `scripts/oa_predictability.py` | grouped CV + cross-cruise test -> `results/predictability[_mean].csv`, `results/predictions_cv*.csv`; `--extra NAME=PATH[:PREFIX]` adds external embeddings (OEFM), `--tag` names the outputs |
| `scripts/paired_bootstrap.py` | paired day-block bootstrap of the R^2 difference between two feature sets -> `results/bootstrap_*.csv` |
| `~/multimodal_seusmbol/eval_results/oa_pilot/` | OEFM embeddings + QC (outside this repo) |
| `data/oa_gomecc_embeddings/` | cluster output, copied back (gitignored) |
| `cluster/stage_oa_set.sh` | copies the manifests into the biogoship repo as the external set `oa_gomecc` |
| `README.md` | step-by-step how-to and the commands to copy results back |
