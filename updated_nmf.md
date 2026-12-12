# Updated NMF analysis: stability, cross-validation and Granite predictability

Working notes for revising the manuscript. Every number is copied from an output file named here. Detailed logs of each run are in `sensitivity/README.md`.

Last updated: 2026-12-12.

---

## 1. What changed and why

**The original analysis** had three steps:
1. Fit NMF to the Hellinger-transformed eDNA tables with a deterministic start (`init="nndsvda"`). The number of components was chosen from test R² and interpretability: 16S k = 7, 18S k = 8.
2. Score every feature set with **one grouped 60/20/20 train/validation/test split**. Groups were event dates, giving about 150 test samples.
3. Pick the best feature set per component from that single test set.

**The revision addresses three problems:**
- **The NMF solutions were never tested for stability.** It was unknown whether a different start gives the same communities, or whether another k is better supported.
- **One test split of ~150 samples is noisy.** Per-component R² moved by up to ±0.1 between splits (18S NMF1: 0.27 on the single split vs 0.52 under CV). Picking the best of ~28 feature sets on that one split inflated the winners (winner's curse).
- **Event-date grouping is not a temporal hold-out.** Cruises last several days, so a held-out day almost always has training samples from the day before or after (§3.2).

---

## 2. NMF stability across random initializations

### 2.1 Method (`sensitivity/nmf_stability.py`)

**Input.** The same matrices as the original NMF (`eDNA_processing/run_hellinger_nmf.py`):
- Replicate-averaged ASV counts, keeping ASVs present in ≥ 2% of samples.
- Hellinger transform: square root of relative abundance per sample.
- 16S: 1,207 samples × 6,203 ASVs. 18S: 1,207 samples × 9,084 ASVs.

**Model.** scikit-learn `NMF`, solver `cd`, Frobenius loss, `max_iter` 2000, `tol` 1e-4. These are the original settings, except that `init="random"` replaces nndsvda.
- k = 3, 4, …, 10.
- 100 independent random initializations per k and assay (seeds 0–99).

**Scale normalization.** NMF is only identified up to a per-component scale: W·D and D⁻¹·H fit equally well. Each component (row of H, the ASV loadings) is rescaled to unit L2 norm, and its sample scores (column of W) are rescaled to match, before any comparison.
- Without this step, identical solutions gave a cophenetic correlation of about 0.8. That is an artifact of the scaling, not instability.

**Stability measures, per assay and k:**
- **Cophenetic correlation** (Brunet et al. 2004).
  1. Assign each sample to its dominant component (argmax of its scores).
  2. Build the consensus matrix: the fraction of runs in which two samples share a component.
  3. Correlate 1 − consensus with the cophenetic distances from average-linkage clustering of it.
  4. A value of 1 means the sample partition is identical across starts.
- **Dispersion** (Kim & Park 2007): the mean of 4·(C − ½)² over sample pairs, where C is the consensus value. 1 means every pair is always together or always apart.
- **Component reproducibility.**
  1. Take the lowest-error run as the reference.
  2. Match every other run's components to it one-to-one (Hungarian algorithm on cosine similarity of the ASV loadings).
  3. Per component, report the median matched cosine and the share of runs with cosine ≥ 0.9.
  4. Call a component **stable** if it reaches cosine ≥ 0.9 in ≥ 90% of runs.
- **Sample-score reproducibility**: Pearson r between matched score columns.
- **Reconstruction error**: mean, SD and minimum across runs.
- **Published solutions**: the nndsvda solutions (16S k7; 18S k8, seed_23 export) are matched to the random-init runs at the same k.

**Outputs** go to `eDNA_data_sources/processed/hellinger_nmf_stability/`:
- `nmf_stability_summary.csv`, `nmf_stability_components.csv`, `nmf_stability_original_match.csv`.
- Per k: the reference solution (`{assay}_k{k}_reference_{scores,components}.csv`, components ordered by stability) and all runs (`{assay}_k{k}_runs.npz`).

### 2.2 Results

This section covers 100 random starts per k, for k = 3–10, in both assays: 1,600 fits in total, run on 2026-12-12. The source is `nmf_stability_summary.csv` and `nmf_stability_components.csv`.

In the table, "error spread" is the SD of the reconstruction error across runs. "Stable components" counts components with cosine ≥ 0.9 to the reference solution in ≥ 90% of runs.

| assay | k | cophenetic | dispersion | stable components | worst component: share of runs ≥ 0.9 | error spread (SD) |
|---|---|---|---|---|---|---|
| 16S | 3 | 1.000 | 1.000 | 3/3 | 1.00 | 0 |
| 16S | 4 | 1.000 | 0.999 | 4/4 | 1.00 | 0 |
| 16S | 5 | 1.000 | 0.999 | 5/5 | 1.00 | 0 |
| 16S | 6 | 1.000 | 1.000 | 6/6 | 1.00 | 0 |
| **16S** | **7** | **1.000** | **1.000** | **7/7** | **1.00** | **0** |
| 16S | 8 | 0.997 | 0.960 | 7/8 | 0.84 | 0.014 |
| 16S | 9 | 0.997 | 0.958 | 7/9 | 0.89 | 0.025 |
| 16S | 10 | 0.980 | 0.914 | 7/10 | 0.41 | 0.022 |
| 18S | 3 | 1.000 | 1.000 | 3/3 | 1.00 | 0 |
| 18S | 4 | 1.000 | 0.998 | 4/4 | 1.00 | 0 |
| 18S | 5 | 0.980 | 0.867 | 2/5 | 0.69 | 0.016 |
| 18S | 6 | 0.997 | 0.933 | 5/6 | 0.85 | 0.041 |
| 18S | 7 | 0.976 | 0.928 | 6/7 | 0.40 | 0.002 |
| **18S** | **8** | **0.978** | **0.922** | **5/8** | **0.66** | **0.007** |
| 18S | 9 | 0.961 | 0.885 | 5/9 | 0.56 | 0.015 |
| 18S | 10 | 0.966 | 0.887 | 5/10 | 0.48 | 0.008 |

**16S.**
- For k = 3–7, every one of the 100 random starts converges to the same solution: identical reconstruction error, matched component cosine 1.000, and cophenetic correlation and dispersion both 1.000.
- From k = 8 upwards, more than one local optimum appears and at least one component varies between starts.
- **k = 7 is the largest k with a unique solution, and it is identical to the published nndsvda k = 7 solution** (all 7 components cosine 1.000; `nmf_stability_original_match.csv`). The published 16S solution needs no change.

**18S.**
- Only k = 3 and 4 have a unique solution.
- **At k = 8 there are exactly two solutions:**
  - 66 of 100 starts reach the lower-error one (error 23.980). This is **identical to the published seed_23 k = 8 solution**: all 8 components have cosine ≥ 0.9999.
  - 34 of 100 reach an alternative (error 23.9945, 0.06% higher; all 34 runs identical to each other).
- **What differs between the two solutions:**
  - Published NMF1, NMF3, NMF7 and NMF8 are the same in both (cosine ≥ 0.98).
  - Published NMF6 (copepod–diatom grazer) has no counterpart in the alternative (best cosine 0.46). Its ASVs are redistributed, mainly into a component that resembles NMF5 (cosine 0.79).
  - NMF5 (picochlorophyte–*Karenia*, cosine 0.81), NMF4 (productive protist mix, 0.90) and NMF2 (0.92) are partly reshaped.
- 18S k = 5–7 are no better: k = 5 is bistable (2/5 stable components), k = 6 has four error levels, and at k = 7 one component reaches cosine ≥ 0.9 in only 40% of runs.

**Interpretation for the paper.**
- **16S k = 7:** the published solution is unique and globally optimal. It is the largest k with that property.
- **18S k = 8:** the published solution is the best-fitting (global) optimum and the most frequent outcome (66% of random starts). Half of its components (NMF1, 3, 7, 8) are fully reproducible.
  - Three components (NMF4–6) depend on the start, so their ecological interpretation should be presented with that caveat.
  - Only k ≤ 4 is fully unique for 18S.

---

## 3. Cross-validation design

### 3.1 Model and folds (`sensitivity/nmf_feature_block_cv.py`; cluster version `sensitivity/cluster_nmf_cv/nmf_cv.py`)

**Model.** CatBoost regression per NMF component: RMSE loss, 300 iterations, learning rate 0.05, depth 6, early stopping after 30 rounds, random seed 7. These match the original runs.

**Cross-validation.**
- 5-fold grouped cross-validation, repeated 3 times with different fold assignments (fold seeds 7, 107, 207).
- Inside each training fold, 15/85 of the groups are held out as the early-stopping validation set. This mirrors the original 70/15/15 protocol.
- Every feature set is evaluated on identical folds.

**Metric.** Pooled out-of-fold R²: every sample is predicted once by a model that never saw it, and R² is computed over all samples. It is averaged over the 3 repeats.

**Rows.** The Granite-matched eDNA samples: 16S 1,118 and 18S 1,099. These are the same rows as the original runs; the original split is reproduced exactly as a check.

**Targets.** The NMF targets are identical to the originals. CV observed values equal the original runs' values to within about 5e-11 for all 15 components.

### 3.2 The three CV schemes

| scheme | held-out unit | groups (16S / 18S) | what it tests |
|---|---|---|---|
| Event-date CV | one sampling day | ~200 dates | new day; neighbouring days of the same cruise remain in training |
| Cruise hold-out CV | one whole cruise (`cruise_id`) | 30 / 30 | new time period (true temporal hold-out) |
| Spatial-block CV | 12.6 km × 12.6 km block (the Granite tile footprint; equirectangular grid) | ~66 | new place on dates already seen |

**How close are held-out samples to training samples?** For each held-out sample, take the gap to the nearest training-sample date (`metadata_no_gear`, NMF1, 3 repeats):

| scheme | training sample on the same day | within 1 day | within 3 days | median gap |
|---|---|---|---|---|
| Event-date (16S / 18S) | 0% | 92–94% | 100% | 1 day |
| Spatial block (16S / 18S) | 95–97% | 100% | 100% | 0 days |

**Cruises do not overlap in time.**
- There are 30 cruises, 2016-07 to 2024-07, each 2–7 days long.
- Samples per cruise: minimum 10, median 40–41, maximum 60.

---

## 4. Results with the published NMF solutions (16S k7, 18S k8)

### 4.1 Mean R² over components (Figure 7c)

Columns are the original single split, event-date CV, cruise CV and spatial-block CV.

| feature set | 16S: single / event / cruise / block | 18S: single / event / cruise / block |
|---|---|---|
| metadata | 0.751 / 0.722 / 0.626 / 0.653 | 0.625 / 0.634 / 0.560 / 0.580 |
| Granite only | 0.321 / 0.404 / 0.343 / 0.422 | 0.320 / 0.358 / 0.296 / 0.379 |
| physicochemistry (all) | 0.568 / 0.488 / 0.365 / 0.504 | 0.369 / 0.401 / 0.330 / 0.433 |
| OWT | 0.189 / 0.219 / 0.180 / 0.215 | 0.137 / 0.168 / 0.143 / 0.167 |
| seascape | 0.163 / 0.210 / 0.180 / 0.182 | 0.182 / 0.171 / 0.141 / 0.139 |
| metadata + Granite | 0.622 / 0.653 / 0.590 / 0.622 | 0.544 / 0.578 / 0.527 / 0.521 |
| metadata + physchem (reduced) | 0.685 / 0.744 / 0.660 / 0.694 | 0.631 / 0.652 / 0.576 / 0.605 |

- **Cruise hold-out is the hardest test for every feature set.**
- **Under spatial blocks, metadata stays below its event-date value, while Granite-only rises above it.**
- **Adding Granite to metadata lowers R² under every scheme**, by 0.04–0.07 on average.

### 4.2 Granite-only R² per component (Figure 7a/b: spatial-block values)

Each line gives single split / event-date / cruise / block.

**16S:**
- NMF1: 0.454 / 0.484 / 0.383 / **0.499**
- NMF2: 0.529 / 0.609 / 0.592 / **0.599**
- NMF3: 0.117 / 0.135 / 0.060 / **0.076**
- NMF4: 0.277 / 0.444 / 0.323 / **0.534**
- NMF5: 0.392 / 0.489 / 0.478 / **0.460**
- NMF6: 0.208 / 0.373 / 0.310 / **0.445**
- NMF7: 0.272 / 0.293 / 0.256 / **0.341**

**18S:**
- NMF1: −0.274 / 0.227 / 0.074 / **0.314**
- NMF2: 0.585 / 0.428 / 0.382 / **0.455**
- NMF3: 0.463 / 0.502 / 0.496 / **0.475**
- NMF4: 0.252 / 0.183 / 0.098 / **0.126**
- NMF5: 0.510 / 0.323 / 0.255 / **0.355**
- NMF6: 0.300 / 0.474 / 0.437 / **0.488**
- NMF7: 0.257 / 0.256 / 0.199 / **0.295**
- NMF8: 0.466 / 0.473 / 0.429 / **0.525**

### 4.3 Does any component need Granite?

This compares the best feature set per component (out of 20 sets), CV winner versus the best set containing Granite. Each paired cluster bootstrap uses 2,000 draws, resampling the scheme's own groups.

- **Event-date CV:** no component is won by a Granite set. The two original Granite winners (16S NMF2, 18S NMF5) now go to metadata + physchem.
- **Spatial-block CV:** Granite sets nominally win 16S NMF2 and 18S NMF3. Both are ties:
  - 16S NMF2: +0.010 [−0.154, 0.161].
  - 18S NMF3: +0.019 [−0.202, 0.193].
- **Cruise CV:** Granite sets nominally win 18S NMF3 and 18S NMF7.
  - 18S NMF3: +0.005 [−0.020, 0.035], a tie.
  - 18S NMF7: the top 3 sets all contain Granite (metadata + Granite + physchem_all = 0.272, best in all 3 repeats). It is +0.045 [−0.019, 0.115] over the best set without Granite (P = 0.09). Suggestive, not significant, on a weakly predicted component.
- **Original winners mostly change:** 11 of 15 components get a new winner under both event-date and block CV. metadata + physchem_reduced wins 16 of 30 component × scheme cells.
  - The original single-split R² of the winners was mostly 0.04–0.10 above their CV values, consistent with the winner's curse.
  - **Figure 8 (best model per component) is dropped from the revision.**

### 4.4 OLCI raw pooled

The raw OLCI tiles were deleted from the cluster (only `satellite/granite_data/{catalogue.csv, products, tile_channel_summary.csv}` remain), so OLCI raw pooled could not be re-evaluated under CV. **It keeps its original single-split values** (mean test R² over components: 16S 0.341, n = 7; 18S 0.274, n = 8; from `catboost_nmf_all_model_best_by_feature.csv`). Re-cutting the tiles from `products/` would be possible only if those raw Sentinel-3 products are still complete. That has not been checked.

---

### 4.5 Does a smaller k change predictability? (cluster run, 2026-12-12)

**Scope.** `sensitivity/cluster_nmf_cv/`, summarized by `summarize_nmf_cv.py`. Outputs: `outputs/summary_by_k.csv` and `outputs/components_by_k.csv`.
- 16S k = 3–7, 18S k = 3–8.
- Metadata, Granite only and metadata + Granite.
- Each of the three CV schemes, 3 repeats × 5 folds.
- Paired cluster bootstrap: 2,000 draws, resampling the scheme's groups; each draw averages R² over components and repeats.

**Reproduction check.** The k = 7 (16S) and k = 8 (18S) tasks reproduce the earlier CV:
- 16S k7 event-date: metadata 0.723 vs 0.722 before; Granite 0.403 vs 0.404; metadata + Granite 0.657 vs 0.653.
- Block and cruise agree within about 0.01. This is attributed to differences between the cluster and laptop software versions.

**Mean R² over components.** Each cell gives metadata / Granite / metadata + Granite, then Δ = (metadata + Granite − metadata) with its 95% CI.

16S:

| k | event-date | cruise | 12.6 km block |
|---|---|---|---|
| 3 | 0.783 / 0.579 / 0.771; Δ −0.013 [−0.028, 0.002] | 0.737 / 0.559 / 0.755; **Δ +0.018 [−0.003, 0.042]** | 0.679 / 0.567 / 0.700; **Δ +0.021 [0.000, 0.041]** |
| 4 | 0.764 / 0.515 / 0.740; Δ −0.024 | 0.725 / 0.472 / 0.718; Δ −0.008 | 0.653 / 0.501 / 0.660; Δ +0.006 [−0.012, 0.027] |
| 5 | 0.764 / 0.486 / 0.728; Δ −0.036 | 0.707 / 0.446 / 0.697; Δ −0.010 | 0.661 / 0.481 / 0.653; Δ −0.008 |
| 6 | 0.753 / 0.441 / 0.700; Δ −0.053 | 0.681 / 0.377 / 0.647; Δ −0.034 | 0.685 / 0.462 / 0.650; Δ −0.036 |
| 7 | 0.723 / 0.403 / 0.657; Δ −0.066 | 0.636 / 0.342 / 0.594; Δ −0.042 | 0.666 / 0.430 / 0.620; Δ −0.046 |

18S:

| k | event-date | cruise | 12.6 km block |
|---|---|---|---|
| 3 | 0.700 / 0.506 / 0.665; Δ −0.035 | 0.636 / 0.475 / 0.637; Δ +0.001 [−0.035, 0.038] | 0.654 / 0.504 / 0.638; Δ −0.016 |
| 4 | 0.701 / 0.486 / 0.666; Δ −0.035 | 0.639 / 0.435 / 0.623; Δ −0.016 | 0.634 / 0.490 / 0.639; Δ +0.005 [−0.031, 0.043] |
| 5 | 0.692 / 0.427 / 0.646; Δ −0.046 | 0.630 / 0.364 / 0.604; Δ −0.026 | 0.631 / 0.420 / 0.591; Δ −0.040 |
| 6 | 0.646 / 0.404 / 0.600; Δ −0.047 | 0.571 / 0.349 / 0.549; Δ −0.022 | 0.603 / 0.410 / 0.554; Δ −0.049 |
| 7 | 0.648 / 0.387 / 0.599; Δ −0.049 | 0.573 / 0.332 / 0.553; Δ −0.021 | 0.592 / 0.390 / 0.537; Δ −0.055 |
| 8 | 0.633 / 0.364 / 0.582; Δ −0.051 | 0.565 / 0.300 / 0.531; Δ −0.034 | 0.575 / 0.371 / 0.524; Δ −0.052 |

**Findings.**
1. **Fewer components are easier to predict, for every feature set.**
   - Granite only rises the most: 16S from 0.43 (k7) to 0.57 (k3) under blocks; 18S from 0.37 (k8) to 0.50 (k3).
   - Part of this is mechanical: broader communities are smoother targets. Mean R² is therefore not directly comparable across k.
2. **The gap between Granite and metadata shrinks steadily as k falls.** Under 16S blocks it is −0.236 at k7 and −0.112 at k3.
3. **Adding Granite to metadata stops hurting at small k.**
   - At 16S k = 3 under spatial-block and cruise CV, it helps slightly: +0.021 [0.000, 0.041] (P(Δ ≤ 0) = 0.02) and +0.018 [−0.003, 0.042] (P = 0.04).
   - It never helps under event-date CV.
4. **The Granite benefit is concentrated in one community: 16S *Prochlorococcus* offshore.**
   - This is NMF2 at k7. The k3 NMF2 component is the same community (cosine 0.99).
   - **16S k7 NMF2 (published solution):** metadata + Granite − metadata = **+0.057 [0.018, 0.092]** under spatial blocks and **+0.057 [0.011, 0.107]** under cruise hold-out; −0.007 [−0.034, 0.022] under event-date.
   - **16S k3 NMF2:** +0.067 [0.019, 0.118] under blocks, +0.036 [0.001, 0.071] under cruise.
   - Granite *alone* equals metadata alone for this community under blocks (Δ +0.02, CI spans 0).
5. **A second, weaker case recurs at every k: 18S dinoflagellate–copepod (published NMF3).** In the published k8 solution, metadata + Granite − metadata = **+0.046 [0.016, 0.081]** under cruise hold-out and +0.059 [−0.024, 0.144] under blocks. The same community at k = 5–7 gives +0.052 to +0.058 under cruise (CI excludes 0) and +0.063 to +0.083 under blocks (CI includes 0). See Appendix A2.
6. **Other components show only weaker signals.**
   - 16S k3 NMF1 (a broad *Synechococcus*–SAR11 / *Picochlorum*–SAR324 community): +0.041 [0.004, 0.081], under cruise CV only.
   - 18S k4 NMF1 (dinoflagellate–copepod, cosine 0.93 to k8 NMF3): +0.083 [−0.013, 0.171] (P = 0.05) under blocks. This matches the nominal block-CV win of a Granite set for 18S k8 NMF3 in §4.3.

**Reading.**
- Satellite embeddings add information beyond metadata only when the model must extrapolate: to new places (blocks) or new cruises. Even then, the gain is in the offshore *Prochlorococcus* community, a water-mass signal visible from space.
- When neighbouring days are in training (event-date CV), metadata already captures it.
- On choosing k: a smaller k raises R², but mostly by predicting coarser targets. The 16S k7 and 18S k8 solutions keep their interpretability, and the key Granite result (16S NMF2) holds at k = 7.

### 4.6 Figure 7 (revised, 2026-12-12)

Built by `figures/make_manuscript_figures_v2.py fig7` and saved as `figures/Manuscript_v2/Figure 7.png`. It uses the published solutions: 16S k = 7 and 18S k = 8.

- **a/b:** Granite-only R² per component under spatial-block CV, from the cluster run. The two components where Granite improves on metadata are shown darker and bold.
  - 16S: NMF1 0.51, NMF2 0.62, NMF3 0.05, NMF4 0.56, NMF5 0.48, NMF6 0.44, NMF7 0.36.
  - 18S: NMF1 0.31, NMF2 0.45, NMF3 0.45, NMF4 0.10, NMF5 0.38, NMF6 0.49, NMF7 0.29, NMF8 0.51.
- **c:** mean R² across components for each single-source feature set under event-date, cruise and spatial-block CV (16S filled, 18S open).
  - Metadata and Granite come from the cluster run (§4.5). Physicochemistry, OWT and seascape come from the laptop feature-block CV (§4.1). The two sources agree within about 0.01 where they overlap.
  - Metadata + Granite is deliberately left out of the figure and reported in the text.
- **d:** metadata versus metadata + Granite for 16S NMF2 (*Prochlorococcus* offshore) and 18S NMF3 (dinoflagellate–copepod) under each scheme. Metadata is blue and metadata + Granite orange in every row. Each row is labelled with Δ only: bold black when the paired-bootstrap 95% CI excludes 0, grey otherwise. The CIs below go in the Results text. Panels d and e share one legend (blue = metadata; orange = metadata + Granite in d, Granite only in e).
  - 16S NMF2: event-date −0.007 [−0.034, 0.022]; cruise **+0.057 [0.011, 0.107]**; block **+0.057 [0.018, 0.092]**.
  - 18S NMF3: event-date −0.004 [−0.036, 0.033]; cruise **+0.046 [0.016, 0.081]**; block +0.059 [−0.024, 0.144].
  - Both are offshore-associated communities, which fits Granite capturing water-mass and offshore conditions that the sampling metadata misses when the model has to extrapolate.
- **e:** mean R² over components under spatial-block CV as k decreases (16S k = 7→3, solid; 18S k = 8→3, dashed), for Granite only and for metadata (y-axis from 0.3). Source: `sensitivity/cluster_nmf_cv/outputs/summary_by_k.csv`.
  - 16S Granite only, k = 7 → 3: 0.430, 0.462, 0.481, 0.501, 0.567. Metadata over the same k: 0.666, 0.685, 0.661, 0.653, 0.679.
  - 18S Granite only, k = 8 → 3: 0.371, 0.390, 0.410, 0.420, 0.490, 0.504. Metadata over the same k: 0.575, 0.592, 0.603, 0.631, 0.634, 0.654.
  - Granite gains steadily as communities become broader, while metadata stays roughly flat (16S) or rises less (18S).
  - Caveat for the text: the targets differ across k, so part of the rise reflects smoother, broader components.

### 4.7 Supplemental Figure 4 (revised): where Granite-only predictions fail

Built by `figures/make_manuscript_figures_v2.py supp4` and saved as `figures/Manuscript_v2/Supplemental Figure 4.png`. Per-sample errors are in `figures/Manuscript_v2/supplemental_figure4_granite_oof_sample_errors.csv`.

**Old version.** It used the single split, mapping only the ~164 validation and test samples (`eDNA_processing/plot_granite_nmf_prediction_error_maps.py`).

**New version.**
- **Model:** out-of-fold Granite-only predictions from the cluster spatial-block CV, using the published 16S k7 and 18S k8 solutions.
- **Coverage:** every sample is held out once, with predictions averaged over the 3 repeats. That covers all 1,118 16S and 1,099 18S samples.
- **Error measure:** RMSE across components of the raw NMF scores, per sample.
- **Mapping:** the mean per site (coordinates rounded to 0.01°) and season, with point size scaled by the number of samples.
- **Colour scale:** the 5th–95th percentile of per-sample RMSE for each assay (16S 0.018–0.076, 18S 0.019–0.072); values beyond are clipped to the ends.

**Per-sample RMSE.**
- 16S: mean 0.040, median 0.037.
- 18S: mean 0.039, median 0.036.

Seasonal means:

| assay | winter | spring | summer | fall |
|---|---|---|---|---|
| 16S | 0.039 | 0.039 | 0.042 | 0.042 |
| 18S | 0.039 | 0.036 | 0.041 | 0.041 |

**Pattern.** Errors are lowest on the offshore West Florida Shelf stations, including the summer offshore transect. They are highest at nearshore stations in the Florida Keys, Florida Bay and the Ten Thousand Islands / southwest coast. This fits Granite carrying offshore water-mass information (§4.5) and doing worst where coastal and benthic processes, not visible in a 12.6 km ocean-colour tile, dominate.

---

## 5. Fish (for the response letter; fish figures unchanged)

**Setup.**
- Combined GF + CRCP + FWC-FIM models: 29,162 events, 30 species, 3-bin CatBoost.
- Four feature sets: metadata, metadata + satellite-matching fields, metadata + Granite, Granite only.
- Three schemes: random rows (like the original), survey month held out, 12.6 km blocks. 3 repeats × 5 folds.

**Result: metadata is the best set in 89 of 90 species × scheme cells; Granite never wins.**

Change in mean presence AUPRC versus metadata, with 95% CI. Columns are random rows / survey month / 12.6 km blocks.

| survey | + Granite | Granite only |
|---|---|---|
| GF | −0.028 / −0.073 / −0.033 | −0.056 / −0.160 / −0.080 |
| CRCP | −0.015 / −0.030 / −0.029 | −0.048 / −0.096 / −0.087 |
| FWC-FIM | −0.024 / −0.039 / −0.022 | −0.177 / −0.248 / −0.205 |

- All 27 CIs exclude 0 (see `sensitivity/README.md`).
- Random-row CV reproduces the single split within 0.03.

---

## 6. Next steps

1. Finish the stability run, then choose the stable k per assay (§2.2).
2. **Cluster CV across k (submitted 2026-12-12):** `sensitivity/cluster_nmf_cv/`, 33 array tasks.
   - Scope: 16S k = 3–7 and 18S k = 3–8, each under event-date, cruise and 12.6 km block CV (3 repeats × 5 folds).
   - Feature sets: metadata, Granite only, metadata + Granite.
   - Targets:
     - k = 7 (16S) and k = 8 (18S) use the published score files, so the numbering matches the paper. They reproduce the earlier CV targets exactly (max difference 5e-11).
     - Every other k uses the lowest-error random-init solution from §2, with components ordered by stability.
   - Question: does a smaller k (fewer, broader communities) raise R², especially for Granite? If not, keep 16S k7 and 18S k8.
   - Note: mean R² over components is not strictly comparable across k, because the targets differ. Compare each feature set's mean R² at each k, and Granite relative to metadata at the same k.
3. Figure 7 regenerated from the final solution (`figures/make_manuscript_figures_v2.py fig7`).

---

## Appendix A. NMF CV across k: all numbers

Values are pooled out-of-fold R², averaged over 3 repeats. Δ is a paired cluster-bootstrap difference with its 95% CI (2,000 draws, resampling the scheme's groups). `*` marks a CI that excludes 0.
Source files: `sensitivity/cluster_nmf_cv/outputs/summary_by_k.csv` and `components_by_k_bootstrap.csv`. Each component of a non-published k is matched to the published community it most resembles; the cosine is in `component_match_to_published.csv`.

### A1. Mean over components

| assay | k | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| 16S | 3 | event-date | 0.783 | 0.579 | 0.771 | -0.013 [-0.028, +0.002] | -0.205 [-0.242, -0.169]* |
| 16S | 3 | cruise | 0.737 | 0.559 | 0.755 | +0.018 [-0.003, +0.042] | -0.178 [-0.222, -0.132]* |
| 16S | 3 | block | 0.679 | 0.567 | 0.700 | +0.021 [+0.000, +0.041]* | -0.112 [-0.205, -0.024]* |
| 16S | 4 | event-date | 0.764 | 0.515 | 0.740 | -0.024 [-0.041, -0.007]* | -0.249 [-0.286, -0.214]* |
| 16S | 4 | cruise | 0.725 | 0.472 | 0.718 | -0.008 [-0.032, +0.017] | -0.253 [-0.293, -0.211]* |
| 16S | 4 | block | 0.653 | 0.501 | 0.660 | +0.006 [-0.012, +0.027] | -0.152 [-0.216, -0.087]* |
| 16S | 5 | event-date | 0.764 | 0.486 | 0.728 | -0.036 [-0.051, -0.022]* | -0.279 [-0.311, -0.249]* |
| 16S | 5 | cruise | 0.707 | 0.446 | 0.697 | -0.010 [-0.031, +0.012] | -0.261 [-0.300, -0.221]* |
| 16S | 5 | block | 0.661 | 0.481 | 0.653 | -0.008 [-0.027, +0.016] | -0.181 [-0.237, -0.124]* |
| 16S | 6 | event-date | 0.753 | 0.441 | 0.700 | -0.053 [-0.070, -0.037]* | -0.312 [-0.344, -0.284]* |
| 16S | 6 | cruise | 0.681 | 0.377 | 0.647 | -0.034 [-0.062, -0.009]* | -0.303 [-0.355, -0.257]* |
| 16S | 6 | block | 0.685 | 0.462 | 0.650 | -0.036 [-0.050, -0.020]* | -0.224 [-0.268, -0.183]* |
| 16S | 7 | event-date | 0.723 | 0.403 | 0.657 | -0.066 [-0.081, -0.051]* | -0.320 [-0.348, -0.295]* |
| 16S | 7 | cruise | 0.636 | 0.342 | 0.594 | -0.042 [-0.068, -0.019]* | -0.295 [-0.345, -0.251]* |
| 16S | 7 | block | 0.666 | 0.430 | 0.620 | -0.046 [-0.067, -0.020]* | -0.236 [-0.284, -0.193]* |
| 18S | 3 | event-date | 0.700 | 0.506 | 0.665 | -0.035 [-0.057, -0.011]* | -0.194 [-0.231, -0.155]* |
| 18S | 3 | cruise | 0.636 | 0.475 | 0.637 | +0.001 [-0.035, +0.038] | -0.161 [-0.223, -0.102]* |
| 18S | 3 | block | 0.654 | 0.504 | 0.638 | -0.016 [-0.056, +0.030] | -0.150 [-0.217, -0.079]* |
| 18S | 4 | event-date | 0.701 | 0.486 | 0.666 | -0.035 [-0.052, -0.017]* | -0.215 [-0.248, -0.183]* |
| 18S | 4 | cruise | 0.639 | 0.435 | 0.623 | -0.016 [-0.048, +0.014] | -0.204 [-0.261, -0.153]* |
| 18S | 4 | block | 0.634 | 0.490 | 0.639 | +0.005 [-0.031, +0.043] | -0.144 [-0.210, -0.080]* |
| 18S | 5 | event-date | 0.692 | 0.427 | 0.646 | -0.046 [-0.065, -0.027]* | -0.265 [-0.298, -0.235]* |
| 18S | 5 | cruise | 0.630 | 0.364 | 0.604 | -0.026 [-0.056, +0.001] | -0.266 [-0.316, -0.225]* |
| 18S | 5 | block | 0.631 | 0.420 | 0.591 | -0.040 [-0.076, +0.000] | -0.211 [-0.273, -0.147]* |
| 18S | 6 | event-date | 0.646 | 0.404 | 0.600 | -0.047 [-0.064, -0.030]* | -0.243 [-0.271, -0.215]* |
| 18S | 6 | cruise | 0.571 | 0.349 | 0.549 | -0.022 [-0.048, +0.002] | -0.222 [-0.268, -0.186]* |
| 18S | 6 | block | 0.603 | 0.410 | 0.554 | -0.049 [-0.077, -0.018]* | -0.193 [-0.244, -0.141]* |
| 18S | 7 | event-date | 0.648 | 0.387 | 0.599 | -0.049 [-0.067, -0.030]* | -0.261 [-0.291, -0.233]* |
| 18S | 7 | cruise | 0.573 | 0.332 | 0.553 | -0.021 [-0.051, +0.007] | -0.241 [-0.285, -0.206]* |
| 18S | 7 | block | 0.592 | 0.390 | 0.537 | -0.055 [-0.091, -0.020]* | -0.201 [-0.249, -0.154]* |
| 18S | 8 | event-date | 0.633 | 0.364 | 0.582 | -0.051 [-0.070, -0.031]* | -0.269 [-0.300, -0.239]* |
| 18S | 8 | cruise | 0.565 | 0.300 | 0.531 | -0.034 [-0.064, -0.010]* | -0.265 [-0.313, -0.226]* |
| 18S | 8 | block | 0.575 | 0.371 | 0.524 | -0.052 [-0.084, -0.019]* | -0.205 [-0.255, -0.159]* |

### A2. The communities where Granite helps, tracked across k

**16S published NMF2 (Prochlorococcus offshore)**

| k | component (cos to published) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| 3 | NMF2 (0.99) | event-date | 0.787 | 0.634 | 0.775 | -0.012 [-0.037, +0.012] | -0.153 [-0.204, -0.102]* |
| 3 | NMF2 (0.99) | cruise | 0.729 | 0.613 | 0.765 | +0.036 [+0.001, +0.071]* | -0.116 [-0.184, -0.055]* |
| 3 | NMF2 (0.99) | block | 0.616 | 0.635 | 0.684 | +0.067 [+0.019, +0.118]* | +0.019 [-0.121, +0.184] |
| 4 | NMF2 (1.00) | event-date | 0.763 | 0.613 | 0.756 | -0.008 [-0.034, +0.020] | -0.150 [-0.204, -0.098]* |
| 4 | NMF2 (1.00) | cruise | 0.699 | 0.583 | 0.742 | +0.042 [+0.003, +0.082]* | -0.116 [-0.190, -0.051]* |
| 4 | NMF2 (1.00) | block | 0.613 | 0.615 | 0.661 | +0.049 [+0.010, +0.089]* | +0.002 [-0.145, +0.153] |
| 5 | NMF4 (1.00) | event-date | 0.763 | 0.613 | 0.755 | -0.008 [-0.035, +0.020] | -0.149 [-0.205, -0.095]* |
| 5 | NMF4 (1.00) | cruise | 0.696 | 0.585 | 0.742 | +0.046 [+0.005, +0.088]* | -0.110 [-0.181, -0.048]* |
| 5 | NMF4 (1.00) | block | 0.612 | 0.614 | 0.663 | +0.050 [+0.008, +0.097]* | +0.001 [-0.150, +0.170] |
| 6 | NMF6 (1.00) | event-date | 0.754 | 0.617 | 0.750 | -0.004 [-0.031, +0.023] | -0.138 [-0.192, -0.084]* |
| 6 | NMF6 (1.00) | cruise | 0.676 | 0.594 | 0.734 | +0.057 [+0.015, +0.103]* | -0.082 [-0.159, -0.011]* |
| 6 | NMF6 (1.00) | block | 0.606 | 0.612 | 0.655 | +0.049 [+0.010, +0.089]* | +0.007 [-0.146, +0.163] |
| 7 | NMF2 (1.00) | event-date | 0.761 | 0.616 | 0.754 | -0.007 [-0.034, +0.022] | -0.145 [-0.200, -0.090]* |
| 7 | NMF2 (1.00) | cruise | 0.682 | 0.590 | 0.738 | +0.057 [+0.011, +0.107]* | -0.091 [-0.166, -0.019]* |
| 7 | NMF2 (1.00) | block | 0.597 | 0.619 | 0.653 | +0.057 [+0.018, +0.092]* | +0.022 [-0.137, +0.187] |

**18S published NMF3 (Dinoflagellate–copepod)**

| k | component (cos to published) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| 3 | NMF2 (0.90) | event-date | 0.753 | 0.593 | 0.722 | -0.031 [-0.060, +0.001] | -0.160 [-0.214, -0.108]* |
| 3 | NMF2 (0.90) | cruise | 0.673 | 0.588 | 0.700 | +0.027 [-0.012, +0.077] | -0.085 [-0.158, -0.003]* |
| 3 | NMF2 (0.90) | block | 0.694 | 0.579 | 0.685 | -0.009 [-0.076, +0.075] | -0.115 [-0.267, +0.046] |
| 4 | NMF1 (0.93) | event-date | 0.739 | 0.589 | 0.724 | -0.015 [-0.045, +0.019] | -0.150 [-0.205, -0.094]* |
| 4 | NMF1 (0.93) | cruise | 0.659 | 0.592 | 0.694 | +0.034 [-0.010, +0.092] | -0.067 [-0.143, +0.021] |
| 4 | NMF1 (0.93) | block | 0.562 | 0.571 | 0.645 | +0.083 [-0.013, +0.171] | +0.009 [-0.194, +0.194] |
| 5 | NMF4 (0.94) | event-date | 0.743 | 0.597 | 0.725 | -0.018 [-0.048, +0.014] | -0.146 [-0.200, -0.090]* |
| 5 | NMF4 (0.94) | cruise | 0.644 | 0.586 | 0.696 | +0.052 [+0.009, +0.105]* | -0.058 [-0.134, +0.021] |
| 5 | NMF4 (0.94) | block | 0.547 | 0.567 | 0.629 | +0.083 [-0.013, +0.175] | +0.021 [-0.199, +0.233] |
| 6 | NMF6 (0.95) | event-date | 0.731 | 0.585 | 0.721 | -0.010 [-0.039, +0.022] | -0.145 [-0.202, -0.087]* |
| 6 | NMF6 (0.95) | cruise | 0.640 | 0.584 | 0.696 | +0.055 [+0.015, +0.108]* | -0.056 [-0.127, +0.018] |
| 6 | NMF6 (0.95) | block | 0.543 | 0.550 | 0.606 | +0.063 [-0.014, +0.134] | +0.006 [-0.209, +0.200] |
| 7 | NMF2 (0.95) | event-date | 0.727 | 0.577 | 0.715 | -0.012 [-0.041, +0.018] | -0.150 [-0.208, -0.092]* |
| 7 | NMF2 (0.95) | cruise | 0.627 | 0.574 | 0.685 | +0.058 [+0.015, +0.105]* | -0.053 [-0.129, +0.022] |
| 7 | NMF2 (0.95) | block | 0.529 | 0.543 | 0.596 | +0.067 [-0.021, +0.145] | +0.014 [-0.226, +0.223] |
| 8 | NMF3 (1.00) | event-date | 0.642 | 0.495 | 0.638 | -0.004 [-0.036, +0.033] | -0.146 [-0.207, -0.078]* |
| 8 | NMF3 (1.00) | cruise | 0.575 | 0.495 | 0.621 | +0.046 [+0.016, +0.081]* | -0.080 [-0.141, -0.020]* |
| 8 | NMF3 (1.00) | block | 0.417 | 0.448 | 0.476 | +0.059 [-0.024, +0.144] | +0.031 [-0.228, +0.206] |

### A3. Every component, every k

The "≈ published" column gives the closest published component and its cosine.

**16S k = 3**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | event-date | 0.748 | 0.560 | 0.744 | -0.005 [-0.028, +0.018] | -0.188 [-0.236, -0.140]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | cruise | 0.690 | 0.541 | 0.731 | +0.041 [+0.004, +0.081]* | -0.149 [-0.218, -0.077]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | block | 0.635 | 0.544 | 0.654 | +0.019 [-0.022, +0.059] | -0.091 [-0.188, +0.005] |
| NMF2 | NMF2 Prochlorococcus offshore (0.99) | event-date | 0.787 | 0.634 | 0.775 | -0.012 [-0.037, +0.012] | -0.153 [-0.204, -0.102]* |
| NMF2 | NMF2 Prochlorococcus offshore (0.99) | cruise | 0.729 | 0.613 | 0.765 | +0.036 [+0.001, +0.071]* | -0.116 [-0.184, -0.055]* |
| NMF2 | NMF2 Prochlorococcus offshore (0.99) | block | 0.616 | 0.635 | 0.684 | +0.067 [+0.019, +0.118]* | +0.019 [-0.121, +0.184] |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.83) | event-date | 0.814 | 0.542 | 0.793 | -0.021 [-0.033, -0.009]* | -0.273 [-0.323, -0.223]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.83) | cruise | 0.791 | 0.524 | 0.769 | -0.022 [-0.041, -0.007]* | -0.267 [-0.302, -0.231]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.83) | block | 0.784 | 0.522 | 0.761 | -0.023 [-0.050, -0.003]* | -0.262 [-0.377, -0.188]* |

**16S k = 4**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | event-date | 0.735 | 0.554 | 0.727 | -0.008 [-0.034, +0.017] | -0.181 [-0.229, -0.134]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | cruise | 0.687 | 0.532 | 0.707 | +0.020 [-0.023, +0.069] | -0.155 [-0.227, -0.082]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (0.94) | block | 0.628 | 0.541 | 0.667 | +0.039 [-0.008, +0.089] | -0.088 [-0.179, +0.001] |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | event-date | 0.763 | 0.613 | 0.756 | -0.008 [-0.034, +0.020] | -0.150 [-0.204, -0.098]* |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | cruise | 0.699 | 0.583 | 0.742 | +0.042 [+0.003, +0.082]* | -0.116 [-0.190, -0.051]* |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | block | 0.613 | 0.615 | 0.661 | +0.049 [+0.010, +0.089]* | +0.002 [-0.145, +0.153] |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.85) | event-date | 0.840 | 0.643 | 0.806 | -0.034 [-0.057, -0.013]* | -0.197 [-0.246, -0.153]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.85) | cruise | 0.813 | 0.609 | 0.782 | -0.031 [-0.064, -0.000]* | -0.204 [-0.262, -0.146]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.85) | block | 0.778 | 0.642 | 0.786 | +0.008 [-0.036, +0.090] | -0.136 [-0.208, -0.041]* |
| NMF4 | NMF3 Cyanobacteria–Rhodobacter mixed (0.96) | event-date | 0.718 | 0.250 | 0.671 | -0.047 [-0.077, -0.020]* | -0.468 [-0.539, -0.398]* |
| NMF4 | NMF3 Cyanobacteria–Rhodobacter mixed (0.96) | cruise | 0.702 | 0.165 | 0.639 | -0.062 [-0.095, -0.033]* | -0.536 [-0.690, -0.413]* |
| NMF4 | NMF3 Cyanobacteria–Rhodobacter mixed (0.96) | block | 0.594 | 0.206 | 0.523 | -0.070 [-0.104, -0.030]* | -0.388 [-0.473, -0.277]* |

**16S k = 5**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | event-date | 0.737 | 0.151 | 0.695 | -0.043 [-0.070, -0.018]* | -0.586 [-0.656, -0.518]* |
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | cruise | 0.730 | 0.075 | 0.665 | -0.065 [-0.090, -0.042]* | -0.655 [-0.850, -0.509]* |
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | block | 0.510 | 0.071 | 0.437 | -0.073 [-0.113, -0.028]* | -0.440 [-0.556, -0.310]* |
| NMF2 | NMF6 Picochlorum–SAR324 subsurface (0.92) | event-date | 0.701 | 0.534 | 0.672 | -0.029 [-0.060, +0.002] | -0.167 [-0.219, -0.116]* |
| NMF2 | NMF6 Picochlorum–SAR324 subsurface (0.92) | cruise | 0.634 | 0.508 | 0.634 | -0.000 [-0.058, +0.059] | -0.127 [-0.216, -0.042]* |
| NMF2 | NMF6 Picochlorum–SAR324 subsurface (0.92) | block | 0.662 | 0.543 | 0.666 | +0.004 [-0.047, +0.057] | -0.119 [-0.195, -0.046]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.84) | event-date | 0.804 | 0.553 | 0.764 | -0.040 [-0.068, -0.015]* | -0.251 [-0.304, -0.202]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.84) | cruise | 0.779 | 0.534 | 0.758 | -0.022 [-0.049, +0.004] | -0.245 [-0.300, -0.189]* |
| NMF3 | NMF5 SAR11–AEGEAN oligotrophic (0.84) | block | 0.701 | 0.521 | 0.713 | +0.011 [-0.054, +0.140] | -0.180 [-0.285, +0.000] |
| NMF4 | NMF2 Prochlorococcus offshore (1.00) | event-date | 0.763 | 0.613 | 0.755 | -0.008 [-0.035, +0.020] | -0.149 [-0.205, -0.095]* |
| NMF4 | NMF2 Prochlorococcus offshore (1.00) | cruise | 0.696 | 0.585 | 0.742 | +0.046 [+0.005, +0.088]* | -0.110 [-0.181, -0.048]* |
| NMF4 | NMF2 Prochlorococcus offshore (1.00) | block | 0.612 | 0.614 | 0.663 | +0.050 [+0.008, +0.097]* | +0.001 [-0.150, +0.170] |
| NMF5 | NMF4 Phytoplankton-associated productive (0.83) | event-date | 0.817 | 0.577 | 0.755 | -0.061 [-0.088, -0.039]* | -0.240 [-0.311, -0.186]* |
| NMF5 | NMF4 Phytoplankton-associated productive (0.83) | cruise | 0.697 | 0.529 | 0.687 | -0.010 [-0.055, +0.043] | -0.168 [-0.265, -0.068]* |
| NMF5 | NMF4 Phytoplankton-associated productive (0.83) | block | 0.821 | 0.654 | 0.786 | -0.035 [-0.058, -0.010]* | -0.166 [-0.211, -0.125]* |

**16S k = 6**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | event-date | 0.746 | 0.160 | 0.704 | -0.042 [-0.067, -0.020]* | -0.586 [-0.659, -0.514]* |
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | cruise | 0.747 | 0.083 | 0.680 | -0.067 [-0.092, -0.044]* | -0.664 [-0.880, -0.507]* |
| NMF1 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | block | 0.508 | 0.095 | 0.457 | -0.051 [-0.079, -0.001]* | -0.413 [-0.523, -0.278]* |
| NMF2 | NMF4 Phytoplankton-associated productive (0.92) | event-date | 0.774 | 0.514 | 0.707 | -0.068 [-0.116, -0.026]* | -0.261 [-0.351, -0.183]* |
| NMF2 | NMF4 Phytoplankton-associated productive (0.92) | cruise | 0.703 | 0.444 | 0.614 | -0.090 [-0.158, -0.018]* | -0.259 [-0.393, -0.134]* |
| NMF2 | NMF4 Phytoplankton-associated productive (0.92) | block | 0.799 | 0.610 | 0.760 | -0.039 [-0.074, +0.009] | -0.189 [-0.245, -0.125]* |
| NMF3 | NMF6 Picochlorum–SAR324 subsurface (1.00) | event-date | 0.752 | 0.411 | 0.675 | -0.077 [-0.111, -0.042]* | -0.340 [-0.409, -0.282]* |
| NMF3 | NMF6 Picochlorum–SAR324 subsurface (1.00) | cruise | 0.603 | 0.312 | 0.584 | -0.020 [-0.088, +0.028] | -0.291 [-0.435, -0.203]* |
| NMF3 | NMF6 Picochlorum–SAR324 subsurface (1.00) | block | 0.761 | 0.463 | 0.693 | -0.068 [-0.104, -0.027]* | -0.298 [-0.355, -0.241]* |
| NMF4 | NMF1 Synechococcus–SAR11 surface core (0.99) | event-date | 0.767 | 0.491 | 0.713 | -0.053 [-0.080, -0.028]* | -0.275 [-0.332, -0.227]* |
| NMF4 | NMF1 Synechococcus–SAR11 surface core (0.99) | cruise | 0.691 | 0.396 | 0.660 | -0.032 [-0.087, +0.025] | -0.295 [-0.398, -0.197]* |
| NMF4 | NMF1 Synechococcus–SAR11 surface core (0.99) | block | 0.767 | 0.520 | 0.705 | -0.062 [-0.086, -0.043]* | -0.247 [-0.296, -0.208]* |
| NMF5 | NMF7 Cyanobacteria–Flavobacteria productive (0.87) | event-date | 0.727 | 0.455 | 0.654 | -0.073 [-0.108, -0.040]* | -0.272 [-0.327, -0.221]* |
| NMF5 | NMF7 Cyanobacteria–Flavobacteria productive (0.87) | cruise | 0.663 | 0.435 | 0.611 | -0.052 [-0.100, -0.006]* | -0.228 [-0.304, -0.157]* |
| NMF5 | NMF7 Cyanobacteria–Flavobacteria productive (0.87) | block | 0.672 | 0.469 | 0.629 | -0.044 [-0.107, +0.036] | -0.203 [-0.293, -0.084]* |
| NMF6 | NMF2 Prochlorococcus offshore (1.00) | event-date | 0.754 | 0.617 | 0.750 | -0.004 [-0.031, +0.023] | -0.138 [-0.192, -0.084]* |
| NMF6 | NMF2 Prochlorococcus offshore (1.00) | cruise | 0.676 | 0.594 | 0.734 | +0.057 [+0.015, +0.103]* | -0.082 [-0.159, -0.011]* |
| NMF6 | NMF2 Prochlorococcus offshore (1.00) | block | 0.606 | 0.612 | 0.655 | +0.049 [+0.010, +0.089]* | +0.007 [-0.146, +0.163] |

**16S k = 7**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF1 Synechococcus–SAR11 surface core (1.00) | event-date | 0.749 | 0.476 | 0.699 | -0.049 [-0.074, -0.026]* | -0.272 [-0.327, -0.225]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (1.00) | cruise | 0.676 | 0.375 | 0.645 | -0.031 [-0.081, +0.016] | -0.301 [-0.392, -0.221]* |
| NMF1 | NMF1 Synechococcus–SAR11 surface core (1.00) | block | 0.752 | 0.505 | 0.697 | -0.055 [-0.076, -0.037]* | -0.247 [-0.294, -0.208]* |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | event-date | 0.761 | 0.616 | 0.754 | -0.007 [-0.034, +0.022] | -0.145 [-0.200, -0.090]* |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | cruise | 0.682 | 0.590 | 0.738 | +0.057 [+0.011, +0.107]* | -0.091 [-0.166, -0.019]* |
| NMF2 | NMF2 Prochlorococcus offshore (1.00) | block | 0.597 | 0.619 | 0.653 | +0.057 [+0.018, +0.092]* | +0.022 [-0.137, +0.187] |
| NMF3 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | event-date | 0.740 | 0.136 | 0.696 | -0.044 [-0.071, -0.019]* | -0.604 [-0.678, -0.535]* |
| NMF3 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | cruise | 0.747 | 0.073 | 0.680 | -0.067 [-0.095, -0.042]* | -0.674 [-0.889, -0.520]* |
| NMF3 | NMF3 Cyanobacteria–Rhodobacter mixed (1.00) | block | 0.510 | 0.050 | 0.437 | -0.073 [-0.103, -0.036]* | -0.460 [-0.603, -0.307]* |
| NMF4 | NMF4 Phytoplankton-associated productive (1.00) | event-date | 0.753 | 0.412 | 0.672 | -0.081 [-0.123, -0.042]* | -0.341 [-0.438, -0.259]* |
| NMF4 | NMF4 Phytoplankton-associated productive (1.00) | cruise | 0.665 | 0.342 | 0.582 | -0.084 [-0.173, -0.006]* | -0.323 [-0.520, -0.164]* |
| NMF4 | NMF4 Phytoplankton-associated productive (1.00) | block | 0.827 | 0.555 | 0.761 | -0.065 [-0.097, -0.034]* | -0.271 [-0.323, -0.218]* |
| NMF5 | NMF5 SAR11–AEGEAN oligotrophic (1.00) | event-date | 0.762 | 0.497 | 0.676 | -0.086 [-0.115, -0.059]* | -0.266 [-0.318, -0.216]* |
| NMF5 | NMF5 SAR11–AEGEAN oligotrophic (1.00) | cruise | 0.728 | 0.481 | 0.656 | -0.072 [-0.116, -0.032]* | -0.247 [-0.316, -0.184]* |
| NMF5 | NMF5 SAR11–AEGEAN oligotrophic (1.00) | block | 0.626 | 0.484 | 0.625 | -0.001 [-0.104, +0.189] | -0.142 [-0.294, +0.163] |
| NMF6 | NMF6 Picochlorum–SAR324 subsurface (1.00) | event-date | 0.747 | 0.384 | 0.666 | -0.081 [-0.116, -0.045]* | -0.363 [-0.429, -0.307]* |
| NMF6 | NMF6 Picochlorum–SAR324 subsurface (1.00) | cruise | 0.585 | 0.299 | 0.557 | -0.028 [-0.104, +0.025] | -0.287 [-0.434, -0.191]* |
| NMF6 | NMF6 Picochlorum–SAR324 subsurface (1.00) | block | 0.754 | 0.442 | 0.683 | -0.071 [-0.106, -0.036]* | -0.311 [-0.367, -0.256]* |
| NMF7 | NMF7 Cyanobacteria–Flavobacteria productive (1.00) | event-date | 0.549 | 0.300 | 0.436 | -0.114 [-0.153, -0.071]* | -0.249 [-0.304, -0.188]* |
| NMF7 | NMF7 Cyanobacteria–Flavobacteria productive (1.00) | cruise | 0.369 | 0.231 | 0.301 | -0.068 [-0.128, -0.009]* | -0.138 [-0.242, -0.038]* |
| NMF7 | NMF7 Cyanobacteria–Flavobacteria productive (1.00) | block | 0.599 | 0.356 | 0.486 | -0.112 [-0.150, -0.079]* | -0.243 [-0.304, -0.189]* |

**18S k = 3**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF2 Picoeukaryote–copepod mixed (0.90) | event-date | 0.796 | 0.594 | 0.759 | -0.037 [-0.052, -0.021]* | -0.202 [-0.242, -0.163]* |
| NMF1 | NMF2 Picoeukaryote–copepod mixed (0.90) | cruise | 0.768 | 0.585 | 0.740 | -0.028 [-0.053, -0.004]* | -0.183 [-0.242, -0.125]* |
| NMF1 | NMF2 Picoeukaryote–copepod mixed (0.90) | block | 0.710 | 0.588 | 0.725 | +0.016 [-0.023, +0.083] | -0.122 [-0.203, -0.019]* |
| NMF2 | NMF3 Dinoflagellate–copepod (0.90) | event-date | 0.753 | 0.593 | 0.722 | -0.031 [-0.060, +0.001] | -0.160 [-0.214, -0.108]* |
| NMF2 | NMF3 Dinoflagellate–copepod (0.90) | cruise | 0.673 | 0.588 | 0.700 | +0.027 [-0.012, +0.077] | -0.085 [-0.158, -0.003]* |
| NMF2 | NMF3 Dinoflagellate–copepod (0.90) | block | 0.694 | 0.579 | 0.685 | -0.009 [-0.076, +0.075] | -0.115 [-0.267, +0.046] |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.90) | event-date | 0.551 | 0.333 | 0.514 | -0.037 [-0.082, +0.013] | -0.218 [-0.283, -0.156]* |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.90) | cruise | 0.467 | 0.252 | 0.472 | +0.006 [-0.068, +0.067] | -0.214 [-0.315, -0.137]* |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.90) | block | 0.558 | 0.344 | 0.504 | -0.054 [-0.095, -0.013]* | -0.214 [-0.272, -0.159]* |

**18S k = 4**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF3 Dinoflagellate–copepod (0.93) | event-date | 0.739 | 0.589 | 0.724 | -0.015 [-0.045, +0.019] | -0.150 [-0.205, -0.094]* |
| NMF1 | NMF3 Dinoflagellate–copepod (0.93) | cruise | 0.659 | 0.592 | 0.694 | +0.034 [-0.010, +0.092] | -0.067 [-0.143, +0.021] |
| NMF1 | NMF3 Dinoflagellate–copepod (0.93) | block | 0.562 | 0.571 | 0.645 | +0.083 [-0.013, +0.171] | +0.009 [-0.194, +0.194] |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (0.88) | event-date | 0.797 | 0.557 | 0.763 | -0.034 [-0.050, -0.019]* | -0.240 [-0.282, -0.199]* |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (0.88) | cruise | 0.775 | 0.543 | 0.744 | -0.031 [-0.049, -0.013]* | -0.231 [-0.286, -0.175]* |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (0.88) | block | 0.688 | 0.516 | 0.711 | +0.023 [-0.005, +0.067] | -0.172 [-0.261, -0.069]* |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.95) | event-date | 0.552 | 0.290 | 0.500 | -0.052 [-0.094, -0.010]* | -0.262 [-0.335, -0.197]* |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.95) | cruise | 0.474 | 0.148 | 0.426 | -0.047 [-0.120, +0.000] | -0.326 [-0.472, -0.231]* |
| NMF3 | NMF1 Paracalanus–Oithona zooplankton (0.95) | block | 0.583 | 0.354 | 0.514 | -0.068 [-0.104, -0.035]* | -0.228 [-0.282, -0.175]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.82) | event-date | 0.716 | 0.507 | 0.677 | -0.039 [-0.064, -0.014]* | -0.210 [-0.257, -0.166]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.82) | cruise | 0.648 | 0.457 | 0.628 | -0.021 [-0.066, +0.027] | -0.191 [-0.253, -0.126]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.82) | block | 0.702 | 0.518 | 0.685 | -0.017 [-0.049, +0.015] | -0.184 [-0.250, -0.129]* |

**18S k = 5**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF4 Productive protist mixed (0.89) | event-date | 0.703 | 0.346 | 0.635 | -0.068 [-0.103, -0.032]* | -0.358 [-0.434, -0.285]* |
| NMF1 | NMF4 Productive protist mixed (0.89) | cruise | 0.670 | 0.297 | 0.606 | -0.064 [-0.108, -0.016]* | -0.372 [-0.468, -0.276]* |
| NMF1 | NMF4 Productive protist mixed (0.89) | block | 0.647 | 0.305 | 0.496 | -0.151 [-0.195, -0.104]* | -0.342 [-0.436, -0.262]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.89) | event-date | 0.719 | 0.474 | 0.673 | -0.045 [-0.071, -0.021]* | -0.244 [-0.295, -0.199]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.89) | cruise | 0.649 | 0.399 | 0.610 | -0.039 [-0.083, +0.007] | -0.250 [-0.338, -0.167]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.89) | block | 0.708 | 0.491 | 0.686 | -0.022 [-0.062, +0.025] | -0.217 [-0.294, -0.141]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.97) | event-date | 0.773 | 0.440 | 0.709 | -0.065 [-0.090, -0.040]* | -0.333 [-0.383, -0.288]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.97) | cruise | 0.758 | 0.393 | 0.675 | -0.083 [-0.116, -0.055]* | -0.365 [-0.432, -0.304]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.97) | block | 0.659 | 0.396 | 0.607 | -0.051 [-0.120, +0.050] | -0.263 [-0.377, -0.113]* |
| NMF4 | NMF3 Dinoflagellate–copepod (0.94) | event-date | 0.743 | 0.597 | 0.725 | -0.018 [-0.048, +0.014] | -0.146 [-0.200, -0.090]* |
| NMF4 | NMF3 Dinoflagellate–copepod (0.94) | cruise | 0.644 | 0.586 | 0.696 | +0.052 [+0.009, +0.105]* | -0.058 [-0.134, +0.021] |
| NMF4 | NMF3 Dinoflagellate–copepod (0.94) | block | 0.547 | 0.567 | 0.629 | +0.083 [-0.013, +0.175] | +0.021 [-0.199, +0.233] |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (0.96) | event-date | 0.522 | 0.277 | 0.489 | -0.033 [-0.081, +0.016] | -0.245 [-0.321, -0.177]* |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (0.96) | cruise | 0.430 | 0.144 | 0.433 | +0.003 [-0.068, +0.053] | -0.286 [-0.413, -0.195]* |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (0.96) | block | 0.596 | 0.341 | 0.535 | -0.061 [-0.100, -0.023]* | -0.255 [-0.311, -0.209]* |

**18S k = 6**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF4 Productive protist mixed (0.88) | event-date | 0.703 | 0.344 | 0.629 | -0.073 [-0.110, -0.036]* | -0.359 [-0.432, -0.289]* |
| NMF1 | NMF4 Productive protist mixed (0.88) | cruise | 0.667 | 0.313 | 0.605 | -0.062 [-0.105, -0.017]* | -0.354 [-0.446, -0.260]* |
| NMF1 | NMF4 Productive protist mixed (0.88) | block | 0.654 | 0.319 | 0.474 | -0.180 [-0.226, -0.131]* | -0.335 [-0.426, -0.254]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.88) | event-date | 0.735 | 0.499 | 0.664 | -0.071 [-0.105, -0.039]* | -0.235 [-0.294, -0.182]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.88) | cruise | 0.610 | 0.441 | 0.571 | -0.040 [-0.085, +0.007] | -0.170 [-0.253, -0.093]* |
| NMF2 | NMF5 Picochlorophyte–Karenia (0.88) | block | 0.742 | 0.537 | 0.680 | -0.062 [-0.102, -0.019]* | -0.205 [-0.277, -0.133]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.96) | event-date | 0.766 | 0.416 | 0.696 | -0.070 [-0.096, -0.047]* | -0.351 [-0.401, -0.303]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.96) | cruise | 0.749 | 0.378 | 0.665 | -0.084 [-0.117, -0.056]* | -0.370 [-0.435, -0.311]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (0.96) | block | 0.631 | 0.360 | 0.597 | -0.034 [-0.099, +0.068] | -0.272 [-0.398, -0.104]* |
| NMF4 | NMF7 Temora–Oikopleura zooplankton (0.96) | event-date | 0.479 | 0.363 | 0.443 | -0.036 [-0.072, -0.002]* | -0.116 [-0.161, -0.073]* |
| NMF4 | NMF7 Temora–Oikopleura zooplankton (0.96) | cruise | 0.345 | 0.313 | 0.384 | +0.039 [-0.020, +0.107] | -0.032 [-0.109, +0.061] |
| NMF4 | NMF7 Temora–Oikopleura zooplankton (0.96) | block | 0.518 | 0.389 | 0.469 | -0.049 [-0.089, -0.009]* | -0.129 [-0.186, -0.076]* |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (1.00) | event-date | 0.465 | 0.216 | 0.446 | -0.019 [-0.064, +0.028] | -0.249 [-0.329, -0.173]* |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (1.00) | cruise | 0.417 | 0.067 | 0.376 | -0.040 [-0.096, -0.002]* | -0.349 [-0.498, -0.249]* |
| NMF5 | NMF1 Paracalanus–Oithona zooplankton (1.00) | block | 0.529 | 0.306 | 0.497 | -0.032 [-0.073, +0.007] | -0.223 [-0.281, -0.170]* |
| NMF6 | NMF3 Dinoflagellate–copepod (0.95) | event-date | 0.731 | 0.585 | 0.721 | -0.010 [-0.039, +0.022] | -0.145 [-0.202, -0.087]* |
| NMF6 | NMF3 Dinoflagellate–copepod (0.95) | cruise | 0.640 | 0.584 | 0.696 | +0.055 [+0.015, +0.108]* | -0.056 [-0.127, +0.018] |
| NMF6 | NMF3 Dinoflagellate–copepod (0.95) | block | 0.543 | 0.550 | 0.606 | +0.063 [-0.014, +0.134] | +0.006 [-0.209, +0.200] |

**18S k = 7**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | event-date | 0.480 | 0.236 | 0.471 | -0.009 [-0.056, +0.039] | -0.243 [-0.322, -0.170]* |
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | cruise | 0.427 | 0.083 | 0.412 | -0.015 [-0.072, +0.027] | -0.344 [-0.491, -0.242]* |
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | block | 0.554 | 0.310 | 0.518 | -0.036 [-0.075, +0.003] | -0.244 [-0.300, -0.191]* |
| NMF2 | NMF3 Dinoflagellate–copepod (0.95) | event-date | 0.727 | 0.577 | 0.715 | -0.012 [-0.041, +0.018] | -0.150 [-0.208, -0.092]* |
| NMF2 | NMF3 Dinoflagellate–copepod (0.95) | cruise | 0.627 | 0.574 | 0.685 | +0.058 [+0.015, +0.105]* | -0.053 [-0.129, +0.022] |
| NMF2 | NMF3 Dinoflagellate–copepod (0.95) | block | 0.529 | 0.543 | 0.596 | +0.067 [-0.021, +0.145] | +0.014 [-0.226, +0.223] |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (1.00) | event-date | 0.761 | 0.430 | 0.681 | -0.079 [-0.120, -0.039]* | -0.331 [-0.393, -0.279]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (1.00) | cruise | 0.720 | 0.370 | 0.625 | -0.095 [-0.154, -0.050]* | -0.350 [-0.441, -0.280]* |
| NMF3 | NMF2 Picoeukaryote–copepod mixed (1.00) | block | 0.650 | 0.407 | 0.603 | -0.047 [-0.132, +0.099] | -0.243 [-0.370, -0.038]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.90) | event-date | 0.728 | 0.490 | 0.649 | -0.079 [-0.115, -0.045]* | -0.238 [-0.296, -0.186]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.90) | cruise | 0.609 | 0.429 | 0.566 | -0.043 [-0.094, +0.008] | -0.180 [-0.268, -0.098]* |
| NMF4 | NMF5 Picochlorophyte–Karenia (0.90) | block | 0.735 | 0.524 | 0.677 | -0.058 [-0.096, -0.017]* | -0.211 [-0.283, -0.140]* |
| NMF5 | NMF7 Temora–Oikopleura zooplankton (0.98) | event-date | 0.410 | 0.302 | 0.383 | -0.027 [-0.061, +0.009] | -0.108 [-0.154, -0.064]* |
| NMF5 | NMF7 Temora–Oikopleura zooplankton (0.98) | cruise | 0.271 | 0.266 | 0.314 | +0.043 [-0.016, +0.112] | -0.006 [-0.085, +0.090] |
| NMF5 | NMF7 Temora–Oikopleura zooplankton (0.98) | block | 0.476 | 0.335 | 0.413 | -0.063 [-0.102, -0.025]* | -0.140 [-0.194, -0.091]* |
| NMF6 | NMF4 Productive protist mixed (1.00) | event-date | 0.724 | 0.215 | 0.679 | -0.046 [-0.069, -0.022]* | -0.510 [-0.585, -0.431]* |
| NMF6 | NMF4 Productive protist mixed (1.00) | cruise | 0.712 | 0.133 | 0.660 | -0.052 [-0.082, -0.025]* | -0.579 [-0.799, -0.428]* |
| NMF6 | NMF4 Productive protist mixed (1.00) | block | 0.512 | 0.119 | 0.330 | -0.182 [-0.292, -0.114]* | -0.394 [-0.528, -0.253]* |
| NMF7 | NMF6 Copepod–diatom grazer (0.99) | event-date | 0.707 | 0.461 | 0.614 | -0.092 [-0.138, -0.040]* | -0.245 [-0.329, -0.164]* |
| NMF7 | NMF6 Copepod–diatom grazer (0.99) | cruise | 0.646 | 0.468 | 0.606 | -0.040 [-0.124, +0.043] | -0.177 [-0.300, -0.061]* |
| NMF7 | NMF6 Copepod–diatom grazer (0.99) | block | 0.686 | 0.495 | 0.620 | -0.065 [-0.105, -0.012]* | -0.190 [-0.253, -0.116]* |

**18S k = 8**

| comp | ≈ published (cos) | scheme | metadata | Granite | md+Granite | md+G − md | G − md |
|---|---|---|---|---|---|---|---|
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | event-date | 0.479 | 0.233 | 0.461 | -0.017 [-0.065, +0.032] | -0.246 [-0.325, -0.172]* |
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | cruise | 0.439 | 0.079 | 0.407 | -0.032 [-0.090, +0.008] | -0.360 [-0.502, -0.263]* |
| NMF1 | NMF1 Paracalanus–Oithona zooplankton (1.00) | block | 0.546 | 0.309 | 0.515 | -0.031 [-0.070, +0.008] | -0.237 [-0.296, -0.184]* |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (1.00) | event-date | 0.766 | 0.451 | 0.696 | -0.070 [-0.114, -0.025]* | -0.315 [-0.375, -0.264]* |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (1.00) | cruise | 0.729 | 0.405 | 0.643 | -0.087 [-0.149, -0.041]* | -0.324 [-0.425, -0.250]* |
| NMF2 | NMF2 Picoeukaryote–copepod mixed (1.00) | block | 0.679 | 0.449 | 0.637 | -0.042 [-0.121, +0.087] | -0.230 [-0.353, -0.043]* |
| NMF3 | NMF3 Dinoflagellate–copepod (1.00) | event-date | 0.642 | 0.495 | 0.638 | -0.004 [-0.036, +0.033] | -0.146 [-0.207, -0.078]* |
| NMF3 | NMF3 Dinoflagellate–copepod (1.00) | cruise | 0.575 | 0.495 | 0.621 | +0.046 [+0.016, +0.081]* | -0.080 [-0.141, -0.020]* |
| NMF3 | NMF3 Dinoflagellate–copepod (1.00) | block | 0.417 | 0.448 | 0.476 | +0.059 [-0.024, +0.144] | +0.031 [-0.228, +0.206] |
| NMF4 | NMF4 Productive protist mixed (1.00) | event-date | 0.729 | 0.189 | 0.682 | -0.047 [-0.067, -0.027]* | -0.540 [-0.614, -0.464]* |
| NMF4 | NMF4 Productive protist mixed (1.00) | cruise | 0.716 | 0.105 | 0.669 | -0.048 [-0.077, -0.022]* | -0.611 [-0.840, -0.455]* |
| NMF4 | NMF4 Productive protist mixed (1.00) | block | 0.495 | 0.098 | 0.314 | -0.182 [-0.304, -0.117]* | -0.397 [-0.524, -0.249]* |
| NMF5 | NMF5 Picochlorophyte–Karenia (1.00) | event-date | 0.665 | 0.340 | 0.620 | -0.045 [-0.080, -0.011]* | -0.325 [-0.406, -0.252]* |
| NMF5 | NMF5 Picochlorophyte–Karenia (1.00) | cruise | 0.563 | 0.230 | 0.527 | -0.036 [-0.097, +0.020] | -0.333 [-0.475, -0.217]* |
| NMF5 | NMF5 Picochlorophyte–Karenia (1.00) | block | 0.615 | 0.376 | 0.611 | -0.004 [-0.052, +0.062] | -0.239 [-0.334, -0.121]* |
| NMF6 | NMF6 Copepod–diatom grazer (1.00) | event-date | 0.720 | 0.469 | 0.605 | -0.115 [-0.172, -0.061]* | -0.251 [-0.337, -0.172]* |
| NMF6 | NMF6 Copepod–diatom grazer (1.00) | cruise | 0.638 | 0.439 | 0.571 | -0.066 [-0.168, +0.027] | -0.198 [-0.336, -0.076]* |
| NMF6 | NMF6 Copepod–diatom grazer (1.00) | block | 0.690 | 0.487 | 0.623 | -0.067 [-0.112, -0.003]* | -0.203 [-0.277, -0.115]* |
| NMF7 | NMF7 Temora–Oikopleura zooplankton (1.00) | event-date | 0.355 | 0.255 | 0.327 | -0.027 [-0.060, +0.008] | -0.100 [-0.146, -0.053]* |
| NMF7 | NMF7 Temora–Oikopleura zooplankton (1.00) | cruise | 0.222 | 0.201 | 0.243 | +0.021 [-0.029, +0.081] | -0.021 [-0.098, +0.062] |
| NMF7 | NMF7 Temora–Oikopleura zooplankton (1.00) | block | 0.434 | 0.292 | 0.369 | -0.065 [-0.103, -0.029]* | -0.142 [-0.194, -0.089]* |
| NMF8 | NMF8 Clausocalanus–Bathycoccus offshore copepod (1.00) | event-date | 0.709 | 0.482 | 0.628 | -0.082 [-0.128, -0.043]* | -0.227 [-0.293, -0.163]* |
| NMF8 | NMF8 Clausocalanus–Bathycoccus offshore copepod (1.00) | cruise | 0.636 | 0.443 | 0.565 | -0.071 [-0.117, -0.024]* | -0.193 [-0.283, -0.104]* |
| NMF8 | NMF8 Clausocalanus–Bathycoccus offshore copepod (1.00) | block | 0.728 | 0.506 | 0.646 | -0.082 [-0.121, -0.045]* | -0.223 [-0.280, -0.172]* |

