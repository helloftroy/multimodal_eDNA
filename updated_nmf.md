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
5. **Other components show only weaker signals.**
   - 16S k3 NMF1 (a broad *Synechococcus*–SAR11 / *Picochlorum*–SAR324 community): +0.041 [0.004, 0.081], under cruise CV only.
   - 18S k4 NMF1 (dinoflagellate–copepod, cosine 0.93 to k8 NMF3): +0.083 [−0.013, 0.171] (P = 0.05) under blocks. This matches the nominal block-CV win of a Granite set for 18S k8 NMF3 in §4.3.

**Reading.**
- Satellite embeddings add information beyond metadata only when the model must extrapolate: to new places (blocks) or new cruises. Even then, the gain is in the offshore *Prochlorococcus* community, a water-mass signal visible from space.
- When neighbouring days are in training (event-date CV), metadata already captures it.
- On choosing k: a smaller k raises R², but mostly by predicting coarser targets. The 16S k7 and 18S k8 solutions keep their interpretability, and the key Granite result (16S NMF2) holds at k = 7.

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
