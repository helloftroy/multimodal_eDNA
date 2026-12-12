# Spatial-block sensitivity + cross-fitted residual heads (2026-12-11)

Scripts
- `spatial_block_sensitivity.py`: 5-fold CV of the original CatBoost setups under
  (a) the original-style split (fish = random rows; eDNA = grouped by event date) and
  (b) 12.6 km spatial blocks (tile footprint). Each training fold holds out a grouped
  validation subset for early stopping (fish 60/20/20, eDNA 70/15/15 as in the originals).
  Stage 2 fits residual heads on cross-fitted out-of-fold (OOF) residuals using the same folds.
  The heads use three feature sets: granite, metadata (control), and granite+metadata.
- `bootstrap_oof.py`: cluster bootstrap (resampling event dates, rows, or blocks; 1000 draws)
  of mean metrics, plus paired differences metadata+Granite − metadata-only. No retraining.
- `fish_sensitivity.sbatch`: fish part on Morrill (MODE=setup once on `service`, then MODE=run).

Outputs: `outputs/` (eDNA done locally; fish pending).

## Ask 1: were residuals in-sample?
No. Both original residual analyses use the metadata model's held-out test split only:
- eDNA (`eDNA_processing/train_granite_nmf_metadata_residual_heads.py`) reloads the saved
  `.cbm` models and predicts the event-date-grouped test split (187 rows/target, 185 Granite-matched).
  The recomputed predictions match the saved `NMF*_predictions.csv` test rows exactly (15/15 targets).
- Fish (`fish/train_granite_residual_heads.py`) reads `predictions.csv` rows with `split == "test"`.
Weaknesses: one split only, so the eDNA heads were scored on n_eval = 56. The fish base split is
random by row (78% of fish test rows share a tile, so share an identical Granite embedding, with a training row).

## eDNA results (local run, 1507 s)
Metadata NMF models, mean test R² over components:

| | original single split | 5-fold event-date CV (mean of folds / pooled OOF) | 5-fold 12.6 km blocks (mean of folds / pooled OOF) |
|---|---|---|---|
| 16S k7 metadata-only (1207 rows) | 0.765 | 0.712 / 0.722 | 0.589 / 0.638 |
| 18S k8 metadata-only (1207 rows) | 0.689 | 0.643 / 0.650 | 0.530 / 0.558 |
| 16S k7 metadata-only (1118 Granite rows) | – | 0.714 / 0.719 | 0.603 / 0.635 |
| 16S k7 metadata+Granite (1118) | – | 0.647 / 0.652 | 0.551 / 0.598 |
| 18S k8 metadata-only (1118) | – | 0.632 / 0.639 | 0.510 / 0.541 |
| 18S k8 metadata+Granite (1118) | – | 0.574 / 0.582 | 0.442 / 0.503 |

Paired bootstrap (pooled OOF), metadata+Granite − metadata-only:
16S random −0.067 [−0.085, −0.049]; 16S blocks −0.037 [−0.068, −0.010];
18S random −0.057 [−0.076, −0.039]; 18S blocks −0.038 [−0.078, −0.005].

Residual heads on cross-fitted OOF residuals (mean over components, pooled OOF; sign positive rate ≈ 0.61):

| | feature set | sign AUROC (random / blocks) | sign AUPRC | abs-residual R² |
|---|---|---|---|---|
| 16S | granite | 0.607 / 0.619 | 0.689 / 0.698 | 0.140 / 0.136 |
| 16S | metadata (control) | 0.598 / 0.622 | 0.674 / 0.698 | 0.275 / 0.272 |
| 16S | granite+metadata | 0.615 / 0.630 | 0.693 / 0.702 | 0.223 / 0.240 |
| 18S | granite | 0.570 / 0.616 | 0.656 / 0.702 | 0.136 / 0.143 |
| 18S | metadata (control) | 0.581 / 0.639 | 0.671 / 0.722 | 0.275 / 0.232 |
| 18S | granite+metadata | 0.579 / 0.624 | 0.662 / 0.712 | 0.219 / 0.188 |

Original (single split, n_eval = 56) residual-sign AUROC: 16S 0.670, 18S 0.654; AUPRC 0.773 / 0.758.
Residual-value R² is ≈ 0 or negative in every configuration.
Reading: Granite does not predict the residuals any better than the same metadata used by the base model.

Note: this run uses all 1,118 Granite-matched rows for 18S as well. The original 18S Granite runs
used the 1,099-row `edna_granite_physchem_manifest_18s_seed23_k8.csv`.

## Fish results (run locally, 1352 s; 10 species, 5,112 events)
Mean over species of the test presence metric (mean of folds; pooled OOF bootstrap in brackets):

| | original single split | 5-fold random rows | 5-fold 12.6 km blocks (421 blocks) |
|---|---|---|---|
| metadata-only AUPRC | 0.644 | 0.624 (pooled 0.619 [0.610, 0.629]) | 0.576 (pooled 0.566 [0.548, 0.585]) |
| metadata+Granite AUPRC | 0.616 | 0.591 (pooled 0.587 [0.578, 0.598]) | 0.535 (pooled 0.533 [0.513, 0.549]) |
| metadata-only AUROC | 0.841 | 0.833 | 0.808 |
| metadata+Granite AUROC | 0.825 | 0.814 | 0.782 |

Paired bootstrap, Granite − metadata-only: AUPRC random −0.032 [−0.037, −0.026], blocks −0.034 [−0.044, −0.024];
AUROC random −0.019 [−0.021, −0.017], blocks −0.026 [−0.031, −0.022].
Test rows sharing a tile with training rows: 86.7% (random), 45.3% (blocks).

Residual heads on cross-fitted OOF residuals of the metadata-only model (mean over species, random / blocks):
abs-residual R²: granite 0.362 / 0.318; metadata control 0.483 / 0.479; granite+metadata 0.458 / 0.447.
residual-value R²: all ≤ 0 (−0.025 to −0.069). Original: abs-residual R² granite 0.249; residual-value −0.060.
For presence/absence data the residual sign equals presence, so it is not a meaningful target for fish.

Cluster steps (not needed now; kept for reruns):
```
# from multimodal_seusmbol/ on the Mac
ssh hmp278@morrill-login.hpc.msstate.edu 'mkdir -p /scratch/morrill/users/hmp278/granite_block_sensitivity'
scp multimodal_granite/sensitivity/{spatial_block_sensitivity.py,bootstrap_oof.py,fish_sensitivity.sbatch} \
    multimodal_granite/fish/gf_maxn_top10_granite_manifest.csv gf_granite_fish_embeddings_bundle.zip \
    hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/
# on Morrill, in that folder
sbatch --account=191001-364393 --partition=service --export=ALL,MODE=setup fish_sensitivity.sbatch
sbatch --account=191001-364393 --export=ALL,MODE=run fish_sensitivity.sbatch
# copy back
scp -r hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/outputs/fish_* multimodal_granite/sensitivity/outputs/
```

## Paired bootstrap on the original single test sets (PI request, 2026-12-11)
Script: `paired_bootstrap_single_split.py`; output: `outputs/paired_bootstrap_single_split.csv` (2,000 draws).
Metadata-only vs metadata+Granite on identical test rows. Whole groups are resampled, not rows.

| | test n | resampled unit (groups) | metadata | +Granite | Δ (95% CI) |
|---|---|---|---|---|---|
| 16S NMF mean R² | 147 | event date (27) | 0.686 | 0.622 | −0.064 [−0.117, −0.024] |
| 16S NMF mean R² | 147 | 12.6 km block (46) | | | −0.064 [−0.097, −0.032] |
| 18S NMF mean R² | 157 | event date (27) | 0.625 | 0.544 | −0.080 [−0.122, −0.043] |
| 18S NMF mean R² | 157 | 12.6 km block (48) | | | −0.080 [−0.120, −0.036] |
| G-FISHER AUPRC | 992 | satellite tile (676) | 0.644 | 0.614 | −0.030 [−0.041, −0.019] |
| G-FISHER AUPRC | 992 | 12.6 km block (295) | | | −0.030 [−0.042, −0.020] |
| CRCP AUPRC | 1,206 | satellite tile (457) | 0.898 | 0.883 | −0.015 [−0.021, −0.009] |
| CRCP AUPRC | 1,206 | 12.6 km block (58) | | | −0.015 [−0.020, −0.010] |
| FWC FIM AUPRC | 3,634 | satellite tile (2,036) | 0.620 | 0.600 | −0.020 [−0.028, −0.013] |
| FWC FIM AUPRC | 3,634 | 12.6 km block (82) | | | −0.020 [−0.028, −0.013] |

The eDNA runs are the feature-block `metadata_no_gear` and `metadata_no_gear_plus_granite` runs (shared 1,118-row event-date split).
The fish runs are combined housekeeping runs 04 vs 05 (shared random row split). Their test sets are identical.
In no case does the CI include 0.

Correction (Ask 14): the combined three-program fish model has 37 metadata columns.
These are 10 numeric (year, month, day-of-year sin/cos, lat, lon, distance to shore and its log10, depth and its log10).
The other 27 are one-hot: program 3, gear 7, region 4, sub-region 13.
The G-FISHER-only model has the 10 numeric only. No Fourier lat/lon basis is used in either.

## Granite-only 5-fold CV (added 2026-12-11)
Run: `spatial_block_sensitivity.py --variants granite_only granite_only_graniterows --skip-heads --tag _granite_only`.
The folds are identical to the main run, so the comparisons are paired.
Comparison: `compare_granite_only.py` produces `outputs/granite_only_comparison.csv` (cluster bootstrap, 2,000 draws, pooled out-of-fold).

| | split | Granite only | metadata only | metadata + Granite | Granite − metadata (95% CI) |
|---|---|---|---|---|---|
| Fish presence AUPRC (chance 0.266) | random rows | 0.558 | 0.619 | 0.587 | −0.061 [−0.067, −0.054] |
| | 12.6 km blocks | 0.491 | 0.566 | 0.533 | −0.076 [−0.093, −0.060] |
| 16S NMF mean R² (1,118 rows) | event date | 0.400 | 0.719 | 0.652 | −0.320 [−0.351, −0.294] |
| | 12.6 km blocks | 0.430 | 0.635 | 0.598 | −0.206 [−0.266, −0.151] |
| 18S NMF mean R² (1,118 rows) | event date | 0.364 | 0.639 | 0.582 | −0.274 [−0.305, −0.246] |
| | 12.6 km blocks | 0.387 | 0.541 | 0.503 | −0.154 [−0.222, −0.093] |

Granite-only versus chance for fish: +0.292 [0.284, 0.302] on random rows and +0.225 [0.207, 0.241] on blocks.
Mean-of-folds values: fish 0.563 / 0.494; 16S 0.386 / 0.351; 18S 0.351 / 0.307.
Reading: Granite alone carries real signal, well above chance.
It loses less than metadata does under spatial blocking (eDNA gap shrinks by about 0.1–0.12 R²).
It is still clearly below metadata, and adding it to metadata lowers performance.

## Best feature set per NMF component under repeated 5-fold CV: 18S NMF5 first (2026-12-11)
Script: `nmf_feature_block_cv.py --assay 18s --targets NMF5 --check-original-split`.
Outputs are in `outputs/nmf_feature_block_cv/18s_NMF5_*`.
Setup: 19 feature sets, the same rows and CatBoost settings as `run_selected_nmf_catboost_blocks.py`.
Each set is fitted on identical folds: 5-fold grouped CV × 3 fold seeds, under both the event-date and 12.6 km block splits.
`olci_raw_pooled` is skipped because it needs the raw tiles.
Checks:
- The original split reproduces exactly (157 test rows), so the cached OWT and seascape rows are aligned.
- Granite embeddings come from the bundle (the tile differs for 80 of 1,099 rows). Refitting the original split gives NMF5 metadata+Granite R² 0.662 vs 0.670 originally.

| 18S NMF5 (Picochlorophyte-Karenia) | event-date CV, pooled R² | 12.6 km block CV, pooled R² |
|---|---|---|
| metadata + physchem reduced | **0.668** (best in 2/3 repeats) | 0.672 (best in 2/3) |
| metadata + physchem all | 0.668 (1/3) | **0.673** (1/3) |
| metadata + physchem all + OWT / + seascape | 0.658 | 0.658 |
| metadata only | 0.653 | 0.642 |
| metadata + Granite (original winner, 0.670 single split) | 0.608 (rank 11/19) | 0.612 (rank 11/19) |
| Granite only | 0.323 | 0.355 |

Paired bootstrap (event-date resampling, per repeat):
- physchem reduced minus metadata+Granite: +0.054 [0.018, 0.094], +0.063 [0.026, 0.104], +0.065 [0.031, 0.101].
- metadata+Granite minus metadata: −0.039 [−0.081, −0.001], −0.053, −0.043 (all CIs below 0).

Conclusion: the 18S NMF5 winner changes from metadata + Granite to metadata + physicochemistry.
The original Granite win was a single-split artefact.

## Best feature set per NMF component, all components (2026-12-11)

Run with `nmf_feature_block_cv.py --assay {18s,16s} --threads 3`; summarized by `summarize_nmf_feature_block_cv.py`.
- 20 feature sets per assay; the original grid minus olci_raw_pooled, plus metadata+Granite+physchem_reduced.
- Two schemes, each 3 repeats × grouped 5-fold: event_date (the original split unit) and 12.6 km blocks.
- R² is pooled out-of-fold R², averaged over the 3 repeats.
- Outputs are in `outputs/nmf_feature_block_cv/`:
  - `cv_winners_vs_original.csv` (per component).
  - `cv_feature_set_means.csv` (per feature set, averaged over components; this is the Fig 7c analogue).
- Paired bootstrap: 2,000 draws, resampling that scheme's CV groups. Each draw averages R² over the 3 repeats.

**Winners (event-date CV, the like-for-like replacement for the single split):**

| comp | original winner (test R²) | CV winner (R²) | best Granite set (R², rank /20) | winner − Granite [95% CI] |
|---|---|---|---|---|
| 16S NMF1 | md+physchem_red (0.782) | md+physchem_red (0.770) | md+G+physchem_all (0.722, 10) | 0.048 [0.029, 0.068] |
| 16S NMF2 | md+G+physchem_all (0.721) | md+physchem_all (0.798) | md+G+physchem_all (0.777, 5) | 0.021 [−0.002, 0.044] |
| 16S NMF3 | md (0.839) | md+physchem_red (0.771) | md+G+physchem_all (0.713, 10) | 0.058 [0.037, 0.083] |
| 16S NMF4 | md (0.867) | md+physchem_red (0.787) | md+G+physchem_all (0.703, 10) | 0.085 [0.057, 0.117] |
| 16S NMF5 | md (0.802) | md_with_gear (0.762) | md+G+physchem_all (0.697, 10) | 0.065 [0.029, 0.102] |
| 16S NMF6 | md_with_gear (0.740) | md+physchem_red (0.736) | md+G+physchem_all (0.640, 10) | 0.096 [0.062, 0.130] |
| 16S NMF7 | md+physchem_red (0.591) | md+physchem_red (0.584) | md+G+physchem_all (0.470, 10) | 0.114 [0.080, 0.145] |
| 18S NMF1 | md_with_gear (0.268) | md+physchem_all (0.524) | md+G+physchem_all (0.481, 8) | 0.043 [0.013, 0.075] |
| 18S NMF2 | md+physchem_all (0.828) | md (0.783) | md+G+physchem_all (0.699, 10) | 0.084 [0.049, 0.120] |
| 18S NMF3 | md+physchem_all+seascape (0.723) | md+physchem_all+seascape (0.694) | md+G+physchem_red (0.671, 5) | 0.023 [−0.005, 0.048] |
| 18S NMF4 | md+physchem_all (0.842) | md (0.739) | md+G+physchem_all (0.689, 10) | 0.050 [0.029, 0.070] |
| 18S NMF5 | md+G (0.670) | md+physchem_red (0.668) | md+G+physchem_all (0.626, 9) | 0.042 [0.011, 0.074] |
| 18S NMF6 | md_with_gear (0.795) | md_with_gear (0.714) | md+G+physchem_red (0.626, 10) | 0.087 [0.022, 0.151] |
| 18S NMF7 | md+owt (0.363) | md+physchem_red (0.385) | md+G+physchem_all (0.351, 6) | 0.034 [−0.001, 0.070] |
| 18S NMF8 | md+physchem_all+seascape (0.755) | md+physchem_red (0.718) | md+G+physchem_all (0.644, 10) | 0.074 [0.040, 0.112] |

- **No component is won by a Granite set under event-date CV.**
  - Both components with a Granite winner originally (16S NMF2, 18S NMF5) now go to metadata+physchem.
  - The Granite set is within noise of the winner in 16S NMF2, 18S NMF3 and 18S NMF7, where the CI touches 0. It is never ahead.
- **Under 12.6 km blocks, Granite sets nominally win two components.** Both are ties:
  - 16S NMF2: md+G+physchem_red 0.689 vs physchem_all 0.679, diff 0.010 [−0.154, 0.161]. It won 0 of 3 repeats individually.
  - 18S NMF3: Granite+physchem_red 0.572 vs md+physchem_red 0.553, diff 0.019 [−0.202, 0.193].
  - Only 66–67 blocks are available, which explains the very wide CIs.
- **Winner changes.** 11 of 15 components change winner under event-date CV (16S 5/7, 18S 6/8). metadata+physchem_reduced wins 16 of the 30 component×scheme cells.
  - The original test R² values were mostly higher than CV, by about 0.04–0.10. That is the expected winner's curse from picking 1 of about 28 models on one test set.
  - The exception is 18S NMF1: 0.27 → 0.52. Its single test split was unrepresentative.
- **Per-feature-set means** (event-date CV; original single-split mean in brackets):
  - 16S:
    - md+physchem_red 0.744 [0.685].
    - md 0.722 [0.751].
    - md+G+physchem_all 0.675 [0.622].
    - md+G 0.653 [0.622].
    - Granite+physchem_all 0.502 [0.415].
    - physchem_all 0.488 [0.568].
    - Granite 0.404 [0.321].
    - OWT+seascape 0.298 [0.294].
  - 18S:
    - md+physchem_red 0.652 [0.631].
    - md 0.634 [0.625].
    - md+G+physchem_all 0.598 [0.562].
    - md+G 0.578 [0.544].
    - Granite+physchem_all 0.455 [0.440].
    - physchem_all 0.401 [0.369].
    - Granite 0.358 [0.320].
    - OWT+seascape 0.236 [0.242].
  - Ranking stable: every set with metadata beats every set without; adding Granite to metadata always lowers R² (by 0.04–0.07); Granite beats OWT/seascape and, in 18S, physchem alone.

**12.6 km block CV, Figure 8A/B analogue (pooled OOF R², mean of 3 repeats; rank out of 20).**
- 11/15 winners change (16S 5/7, 18S 6/8).

| comp | original winner (test R²) | block-CV winner (R²) | orig winner's block-CV R² (rank) | best Granite set (R², rank) |
|---|---|---|---|---|
| 16S NMF1 | md+physchem_red (0.782) | same (0.771) | 0.771 (1) | md+G+physchem_all (0.720, 10) |
| 16S NMF2 | md+G+physchem_all (0.721) | **md+G+physchem_red (0.689)** | 0.678 (5) | winner; vs physchem_all 0.679: +0.010 [−0.154, 0.161] |
| 16S NMF3 | md (0.839) | md+physchem_all+seascape (0.585) | 0.541 (6) | md+G+physchem_all (0.522, 9) |
| 16S NMF4 | md (0.867) | md+physchem_red (0.838) | 0.818 (6) | md+G+physchem_red (0.783, 10) |
| 16S NMF5 | md (0.802) | md+physchem_all (0.673) | 0.624 (10) | md+G+physchem_red (0.639, 6) |
| 16S NMF6 | md_with_gear (0.740) | md+physchem_red (0.775) | 0.752 (6) | md+G+physchem_all (0.680, 10) |
| 16S NMF7 | md+physchem_red (0.591) | same (0.604) | 0.604 (1) | md+G+physchem_all (0.519, 10) |
| 18S NMF1 | md_with_gear (0.268) | md+physchem_red (0.558) | 0.543 (5) | md+G+physchem_all (0.519, 9) |
| 18S NMF2 | md+physchem_all (0.828) | md+physchem_red (0.773) | 0.771 (2) | md+G+physchem_red (0.710, 7) |
| 18S NMF3 | md+physchem_all+seascape (0.723) | **G+physchem_red (0.572)** | 0.518 (9) | winner; vs md+physchem_red 0.553: +0.019 [−0.202, 0.193] |
| 18S NMF4 | md+physchem_all (0.842) | same (0.461) | 0.461 (1) | md+G+physchem_all (0.316, 10) |
| 18S NMF5 | md+G (0.670) | md+physchem_all (0.673) | 0.612 (12) | md+G+physchem_all (0.638, 7) |
| 18S NMF6 | md_with_gear (0.795) | same (0.715) | 0.715 (1) | md+G+physchem_red (0.631, 10) |
| 18S NMF7 | md+owt (0.363) | md+physchem_red (0.441) | 0.385 (8) | md+G+physchem_all (0.385, 9) |
| 18S NMF8 | md+physchem_all+seascape (0.755) | md+physchem_red (0.736) | 0.726 (5) | md+G+physchem_all (0.679, 10) |

**Granite-only R² per component (Fig 7a/b): original single split → event-date CV → block CV (block rank out of 20).**
- 16S, mean 0.321 → 0.404 → 0.422:
  - NMF1: 0.454 → 0.484 → 0.499 (16).
  - NMF2: 0.529 → 0.609 → 0.599 (11).
  - NMF3: 0.117 → 0.135 → 0.076 (17).
  - NMF4: 0.277 → 0.444 → 0.534 (17).
  - NMF5: 0.392 → 0.489 → 0.460 (17).
  - NMF6: 0.208 → 0.373 → 0.445 (16).
  - NMF7: 0.272 → 0.293 → 0.341 (17).
- 18S, mean 0.320 → 0.358 → 0.379:
  - NMF1: −0.274 → 0.227 → 0.314 (17).
  - NMF2: 0.585 → 0.428 → 0.455 (17).
  - NMF3: 0.463 → 0.502 → 0.475 (12).
  - NMF4: 0.252 → 0.183 → 0.126 (16).
  - NMF5: 0.510 → 0.323 → 0.355 (15).
  - NMF6: 0.300 → 0.474 → 0.488 (17).
  - NMF7: 0.257 → 0.256 → 0.295 (15).
  - NMF8: 0.466 → 0.473 → 0.525 (17).

**Check: the NMF targets are unchanged.**
- In the CV output, observed NMF scores equal the original feature-block run predictions files (`*_metadata_no_gear_2026071*`) for all 15 components.
  - Same rows: 1,118 for 16S, 1,099 for 18S.
  - Max |difference| is about 5e-11 (CSV rounding).
- What changed is only the evaluation: a single test set of about 150 samples became pooled 5-fold OOF over all samples, repeated 3 times.

## Fish feature-set CV: combined GF + CRCP + FWC-FIM (set up 2026-12-11, runs on Morrill)
- **Script:** `fish_feature_set_cv.py`, the fish analogue of `nmf_feature_block_cv.py`.
- **Inputs:** the exact feature matrices of combined runs 01/03/04/05 (29,162 events, 30 species). They are packed into `fish_combined_feature_sets.npz` by `--prepare`.
  - Verified that run 05 equals [01 | 04].
  - Verified that the original 60/20/20 split is reproduced by `split_indices(29162, .2, .2, 7)`.
- **Feature sets:**
  - `metadata` (run 04, 37 features).
  - `metadata_housekeeping` (run 03, 41).
  - `metadata_plus_granite` (run 05).
  - `granite_only` (run 01).
- **Model:** 3-bin CatBoost, 500 iterations, lr 0.05, depth 6, early stopping 50 on an inner validation split. The hotspot threshold is the 75th percentile of training positives, recomputed per fold.
- **Schemes:** random rows, year_month (each survey month held out whole, a temporal hold-out; GF dates are month-resolution; 101 groups) and 12.6 km blocks; 3 repeats with fold seeds 7/8/9.
- **Array:** 27 tasks, one per (scheme, repeat, program).
- **Summary:** `summarize_fish_feature_set_cv.py` → `outputs/fish_feature_set_cv/`:
  - `fish_cv_summary.csv`.
  - `fish_cv_winners_vs_original.csv`.
  - `fish_cv_program_means.csv` (with paired bootstraps).
  - Resampling units: tiles for the random scheme, survey months for year_month, blocks for the block scheme.
- **Timing:** about 25 s per FWC fit with 549 features at 3 threads, about 7 h locally in total.

```
# from multimodal_seusmbol/ on the Mac
ssh hmp278@morrill-login.hpc.msstate.edu 'mkdir -p /scratch/morrill/users/hmp278/granite_block_sensitivity'
scp multimodal_granite/sensitivity/{fish_feature_set_cv.py,fish_feature_set_cv.sbatch,fish_combined_feature_sets.npz} \
    hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/
# on Morrill, in that folder. Env = shared conda_envs/faire-agent (NEW_PROJECT_MORRILL_CONTEXT.md); the setup job pip-installs catboost/scikit-learn into it only if missing, and is harmless to rerun
sbatch --account=191001-364393 --partition=service --array=0 --export=ALL,MODE=setup fish_feature_set_cv.sbatch
sbatch --account=191001-364393 fish_feature_set_cv.sbatch
# copy back, then summarize locally
scp -r hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/outputs/fish_feature_set_cv multimodal_granite/sensitivity/outputs/
~/miniforge3/bin/python3 multimodal_granite/sensitivity/summarize_fish_feature_set_cv.py
```

## Are event-date folds temporally clustered? No (checked 2026-12-11)
For each held-out sample: the gap to the nearest training-sample date (`metadata_no_gear` OOF, NMF1, 3 repeats).

| scheme | same day in training | within 1 day | within 3 days | median gap |
|---|---|---|---|---|
| event_date (16S / 18S) | 0% | 92–94% | 100% | 1 day |
| block 12.6 km (16S / 18S) | 95–97% | 100% | 100% | 0 days |

- Each fold spans 2016–2024. Cruises last several days, and each day is its own group, so adjacent days of a held-out day's cruise sit in training. Event-date CV therefore tests a new day, not a new period.
- Block CV is purely spatial: held-out stations share dates with training stations.
- A true temporal hold-out is a **cruise-grouped CV**. Each assay has 30 `cruise_id`s, each 2–7 days long, and none overlap in time.
- The cruise run uses `nmf_feature_block_cv.py --schemes cruise --tag _cruise` with all 20 sets. Logs are `nmf_cv_{18s,16s}_cruise.log`.
- The same issue applies to the fish random-row split, so `fish_feature_set_cv.py` now has a `year_month` scheme.

### OLCI raw pooled (raw tiles only on Morrill)
- `olci_export_tiles.csv` lists 2,217 rows across 980 tiles. `export_olci_raw_pooled.py` builds 85 features, using the same computation as `olci_raw_pooled_features()`.
- Then run, locally:
  `nmf_feature_block_cv.py --assay {18s,16s} --blocks olci_raw_pooled --schemes event_date block12.6km cruise --tag _olci`.
```
scp multimodal_granite/sensitivity/{export_olci_raw_pooled.py,export_olci_raw_pooled.sbatch,olci_export_tiles.csv} \
    hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/
# on Morrill (tiles expected at /scratch/morrill/users/hmp278/multimodal_eDNA/satellite/granite_data/tiles/YYYY/MM/)
sbatch --account=191001-364393 export_olci_raw_pooled.sbatch
scp hmp278@morrill-login.hpc.msstate.edu:/scratch/morrill/users/hmp278/granite_block_sensitivity/olci_raw_pooled_features.csv multimodal_granite/sensitivity/
```

## Cruise-grouped CV results (eDNA, 2026-12-11)
- Run with `nmf_feature_block_cv.py --schemes cruise --tag _cruise`, 3 repeats × 5 folds, all 20 sets.
- Outputs: `outputs/nmf_feature_block_cv/{16s,18s}_..._cruise_{summary,oof,fold_metrics}`.

**Mean pooled R² over components (single split / event-date CV / cruise CV / 12.6 km block CV):**

| set | 16S | 18S |
|---|---|---|
| metadata | 0.751 / 0.722 / 0.626 / 0.653 | 0.625 / 0.634 / 0.560 / 0.580 |
| Granite only | 0.321 / 0.404 / 0.343 / 0.422 | 0.320 / 0.358 / 0.296 / 0.379 |
| physchem_all | 0.568 / 0.488 / 0.365 / 0.504 | 0.369 / 0.401 / 0.330 / 0.433 |
| OWT | 0.189 / 0.219 / 0.180 / 0.215 | 0.137 / 0.168 / 0.143 / 0.167 |
| seascape | 0.163 / 0.210 / 0.180 / 0.182 | 0.182 / 0.171 / 0.141 / 0.139 |
| metadata+Granite | 0.622 / 0.653 / 0.590 / 0.622 | 0.544 / 0.578 / 0.527 / 0.521 |
| metadata+physchem_red | 0.685 / 0.744 / 0.660 / 0.694 | 0.631 / 0.652 / 0.576 / 0.605 |

- The cruise hold-out is the hardest test for every set.
  - Metadata drops 0.10 (16S) and 0.07 (18S) from event-date CV.
  - Granite only drops 0.06 in both.
  - Physchem drops the most in 16S (0.12).
- Under spatial blocks, Granite only rises above its event-date value while metadata falls.
- **Cruise-CV winners.**
  - 16S: all metadata(+physchem) sets.
  - 18S NMF3: md+G+physchem_all 0.647 vs md+physchem_all+owt 0.642, diff +0.005 [−0.020, 0.035]. This is a tie.
  - 18S NMF7: the top 3 sets all contain Granite (md+G+physchem_all 0.272, won all 3 repeats). It is +0.045 [−0.019, 0.115] over the best set without Granite (md+physchem_red 0.227), with P(diff ≤ 0) = 0.09. Suggestive, not significant.
- **Granite-only per component (single / event / cruise / block):**
  - 16S:
    - NMF1: 0.454 / 0.484 / 0.383 / 0.499.
    - NMF2: 0.529 / 0.609 / 0.592 / 0.599.
    - NMF3: 0.117 / 0.135 / 0.060 / 0.076.
    - NMF4: 0.277 / 0.444 / 0.323 / 0.534.
    - NMF5: 0.392 / 0.489 / 0.478 / 0.460.
    - NMF6: 0.208 / 0.373 / 0.310 / 0.445.
    - NMF7: 0.272 / 0.293 / 0.256 / 0.341.
  - 18S:
    - NMF1: −0.274 / 0.227 / 0.074 / 0.314.
    - NMF2: 0.585 / 0.428 / 0.382 / 0.455.
    - NMF3: 0.463 / 0.502 / 0.496 / 0.475.
    - NMF4: 0.252 / 0.183 / 0.098 / 0.126.
    - NMF5: 0.510 / 0.323 / 0.255 / 0.355.
    - NMF6: 0.300 / 0.474 / 0.437 / 0.488.
    - NMF7: 0.257 / 0.256 / 0.199 / 0.295.
    - NMF8: 0.466 / 0.473 / 0.429 / 0.525.

## Fish feature-set CV results (2026-12-12)
Per-species bootstraps are in `outputs/fish_feature_set_cv/fish_cv_winners_vs_original.csv`; the summary is in `fish_cv_summary.csv`.
- **Per-species winner by presence AUPRC** (30 species × 3 schemes):
  - `metadata` wins 89 of 90.
  - `metadata_housekeeping` wins 1 (block scheme).
  - No Granite-containing set wins any species under any scheme.
- **Mean presence AUPRC** (single split / random-row CV / survey-month CV / 12.6 km block CV):

| program (prevalence) | metadata | metadata+Granite | Granite only | metadata_housekeeping |
|---|---|---|---|---|
| GF (0.27) | 0.644 / 0.619 / 0.570 / 0.572 | 0.614 / 0.591 / 0.497 / 0.538 | 0.587 / 0.563 / 0.410 / 0.491 | 0.633 / 0.607 / 0.548 / 0.557 |
| CRCP (0.71) | 0.898 / 0.898 / 0.851 / 0.861 | 0.883 / 0.883 / 0.821 / 0.832 | 0.850 / 0.849 / 0.755 / 0.775 | 0.883 / 0.884 / 0.824 / 0.839 |
| FWC-FIM (0.27) | 0.620 / 0.624 / 0.597 / 0.564 | 0.600 / 0.600 / 0.558 / 0.541 | 0.444 / 0.447 / 0.349 / 0.358 | 0.606 / 0.606 / 0.580 / 0.549 |

- **Hotspot AUPRC, present rows only**, in the same order:
  - GF:
    - metadata 0.404 / 0.424 / 0.427 / 0.466.
    - Granite only 0.378 / 0.390 / 0.379 / 0.436.
  - CRCP:
    - metadata 0.522 / 0.520 / 0.449 / 0.466.
    - Granite only 0.452 / 0.450 / 0.334 / 0.371.
  - FWC:
    - metadata 0.430 / 0.448 / 0.426 / 0.409.
    - Granite only 0.349 / 0.352 / 0.301 / 0.309.
- **Random-row CV reproduces the single split closely**, within 0.00–0.03.
- **Unlike eDNA, fish Granite-only does not gain under spatial blocks.** It loses the most of any set under the month hold-out:
  - GF: −0.15.
  - CRCP: −0.09.
  - FWC: −0.10.

**Paired cluster bootstrap, Δ mean presence AUPRC vs metadata** (2,000 draws; `fish_cv_program_means.csv`).
- Resampled units: tiles (random-row scheme), survey months (year_month), 12.6 km blocks (block scheme).
- All 27 CIs exclude 0, and all are negative (P(Δ ≤ 0) = 1.0).

| survey | comparison | random rows | survey month | 12.6 km blocks |
|---|---|---|---|---|
| GF | +Granite | −0.028 [−0.033, −0.023] | −0.073 [−0.081, −0.063] | −0.033 [−0.041, −0.026] |
| GF | Granite only | −0.056 [−0.064, −0.050] | −0.160 [−0.178, −0.139] | −0.080 [−0.094, −0.067] |
| CRCP | +Granite | −0.015 [−0.017, −0.012] | −0.030 [−0.036, −0.024] | −0.029 [−0.034, −0.025] |
| CRCP | Granite only | −0.048 [−0.054, −0.044] | −0.096 [−0.109, −0.085] | −0.087 [−0.101, −0.077] |
| FWC-FIM | +Granite | −0.024 [−0.028, −0.020] | −0.039 [−0.043, −0.034] | −0.022 [−0.029, −0.016] |
| FWC-FIM | Granite only | −0.177 [−0.184, −0.170] | −0.248 [−0.258, −0.237] | −0.205 [−0.218, −0.188] |

- metadata_housekeeping − metadata is −0.012 to −0.027 everywhere. The extra tile/match fields also hurt slightly.
