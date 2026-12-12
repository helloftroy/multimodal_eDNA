#!/usr/bin/env python3
"""NMF stability across random initializations (16S and 18S Hellinger matrices, k = 3..10).

Same input and solver settings as eDNA_processing/run_hellinger_nmf.py (replicate-averaged, ≥2%-prevalence
ASV table, Hellinger transform; sklearn NMF, solver=cd, Frobenius loss, max_iter 2000, tol 1e-4), but with
init="random" and N independent seeds per k instead of the deterministic nndsvda start.

Per k it reports:
  Components are scaled to unit L2 norm (scores rescaled to match) to remove NMF's scale ambiguity.
  cophenetic correlation  (Brunet et al. 2004): consensus matrix of hard sample assignments (argmax of W),
                          average-linkage on 1 − consensus; 1 = perfectly reproducible clustering.
  dispersion              (Kim & Park 2007): mean of 4·(C − ½)² over sample pairs; 1 = all-or-nothing consensus.
  component reproducibility: every run's components (rows of H, ASV loadings) are Hungarian-matched to the
                          lowest-error run's by cosine similarity. Per component: median matched cosine across
                          runs, and the share of runs with cosine ≥ 0.9. Per k: mean of the per-component medians
                          and the weakest component's median.
  sample-score reproducibility: same, on matched columns of W (Pearson r).
  reconstruction error   (mean, sd, min across runs).
It also matches the published nndsvda solutions (16S k7, 18S k8 seed_23) to each k's reference run.

Outputs (eDNA_data_sources/processed/hellinger_nmf_stability/):
  nmf_stability_summary.csv, nmf_stability_components.csv, nmf_stability_original_match.csv,
  {assay}_k{k}_reference_{scores,components}.csv (lowest-error random-init solution, components sorted by
  median stability), {assay}_k{k}_runs.npz (all W/H, for later use).
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.decomposition import NMF

PROJECT = Path(__file__).resolve().parents[2]
EXPORTS = PROJECT / "eDNA_data_sources/processed/hellinger_nmf_exports"
OUT = PROJECT / "eDNA_data_sources/processed/hellinger_nmf_stability"
MATRIX = {"16s": EXPORTS / "16s_replicate_averaged_asv_hellinger_prevalence_ge2pct.csv",
          "18s": EXPORTS / "18s_replicate_averaged_asv_hellinger_prevalence_ge2pct.csv"}
PUBLISHED = {"16s": (7, EXPORTS / "16s_hellinger_nmf_k7_components.csv", EXPORTS / "16s_hellinger_nmf_k7_scores.csv"),
             "18s": (8, PROJECT / "eDNA_data_sources/processed/hellinger_nmf_seed_sensitivity/seed_23/18s_hellinger_nmf_k8_components.csv",
                     PROJECT / "eDNA_data_sources/processed/hellinger_nmf_seed_sensitivity/seed_23/18s_hellinger_nmf_k8_scores.csv")}

_X = None


def _init(path):
    global _X
    _X = pd.read_csv(path, index_col=0).to_numpy(np.float64)


def _fit(job):
    k, seed = job
    m = NMF(n_components=k, init="random", solver="cd", beta_loss="frobenius", max_iter=2000, tol=1e-4,
            random_state=seed, shuffle=True)
    W = m.fit_transform(_X)
    H = m.components_
    # remove NMF's scale ambiguity (W·D, D⁻¹·H): unit-L2 components, scores rescaled to match
    norm = np.maximum(np.linalg.norm(H, axis=1), 1e-12)
    W, H = W * norm, H / norm[:, None]
    return k, seed, W.astype(np.float32), H.astype(np.float32), float(m.reconstruction_err_), int(m.n_iter_)


def cos_matrix(A, B):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return A @ B.T


def corr_matrix(A, B):  # columns of A vs columns of B
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    B = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
    return A.T @ B / len(A)


def match(ref_H, H):
    """Hungarian match of H rows to ref_H rows by cosine; returns perm (ref index -> H index) and cosines."""
    C = cos_matrix(ref_H, H)
    r, c = linear_sum_assignment(-C)
    perm = np.empty(len(r), int)
    perm[r] = c
    return perm, C[np.arange(len(r)), perm]


def consensus_stats(labels):
    """labels: (runs, samples) hard assignments. Returns cophenetic correlation and dispersion."""
    n = labels.shape[1]
    C = np.zeros((n, n))
    for lab in labels:
        C += lab[:, None] == lab[None, :]
    C /= len(labels)
    D = 1 - C
    np.fill_diagonal(D, 0)
    d = squareform(D, checks=False)
    coph, _ = cophenet(linkage(d, "average"), d)
    iu = np.triu_indices(n, 1)
    disp = float(np.mean(4 * (C[iu] - 0.5) ** 2))
    return float(coph), disp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assays", nargs="+", default=["16s", "18s"])
    p.add_argument("--k", nargs="+", type=int, default=list(range(3, 11)))
    p.add_argument("--n-runs", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summ, comp_rows, orig_rows = [], [], []
    for assay in a.assays:
        X = pd.read_csv(MATRIX[assay], index_col=0)
        samples, asvs = X.index.to_numpy(), X.columns.to_numpy()
        t0 = time.time()
        jobs = [(k, s) for k in a.k for s in range(a.n_runs)]
        res = {}
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(MATRIX[assay],)) as ex:
            for k, seed, W, H, err, it in ex.map(_fit, jobs, chunksize=4):
                res.setdefault(k, []).append((seed, W, H, err, it))
        print(f"[{assay}] {len(jobs)} fits in {time.time() - t0:.0f} s ({X.shape[0]} samples × {X.shape[1]} ASVs)", flush=True)
        pub_k, pub_comp, pub_scores = PUBLISHED[assay]
        for k in a.k:
            runs = sorted(res[k], key=lambda r: r[0])
            errs = np.array([r[3] for r in runs])
            ref = int(np.argmin(errs))
            Wr, Hr = runs[ref][1], runs[ref][2]
            comp_cos = np.zeros((len(runs), k)); score_r = np.zeros((len(runs), k))
            for i, (_, W, H, _, _) in enumerate(runs):
                perm, cs = match(Hr, H)
                comp_cos[i] = cs
                score_r[i] = np.diag(corr_matrix(Wr, W[:, perm]))
            others = np.arange(len(runs)) != ref
            med = np.median(comp_cos[others], axis=0)
            share = np.mean(comp_cos[others] >= 0.9, axis=0)
            smed = np.median(score_r[others], axis=0)
            order = np.argsort(-med)  # reference components sorted by stability
            labels = np.array([r[1].argmax(1) for r in runs])
            coph, disp = consensus_stats(labels)
            summ.append(dict(assay=assay, k=k, n_runs=len(runs), cophenetic=coph, dispersion=disp,
                             comp_cos_mean_median=float(med.mean()), comp_cos_min_median=float(med.min()),
                             comp_share_ge_0p9_mean=float(share.mean()), comp_share_ge_0p9_min=float(share.min()),
                             score_r_mean_median=float(smed.mean()), score_r_min_median=float(smed.min()),
                             n_components_stable_0p9=int(np.sum(share >= 0.9)),
                             err_mean=float(errs.mean()), err_sd=float(errs.std()), err_min=float(errs.min()),
                             n_iter_median=float(np.median([r[4] for r in runs]))))
            for rank, j in enumerate(order, 1):
                top = np.argsort(-Hr[j])[:5]
                comp_rows.append(dict(assay=assay, k=k, component=f"NMF{rank}", ref_index=int(j),
                                      median_cos=float(med[j]), q10_cos=float(np.quantile(comp_cos[others, j], 0.1)),
                                      share_cos_ge_0p9=float(share[j]), median_score_r=float(smed[j]),
                                      top_asvs=";".join(asvs[top])))
            pd.DataFrame(Wr[:, order], index=samples, columns=[f"NMF{i}" for i in range(1, k + 1)]).rename_axis("group_id") \
                .to_csv(OUT / f"{assay}_k{k}_reference_scores.csv")
            pd.DataFrame(Hr[order].T, index=asvs, columns=[f"NMF{i}" for i in range(1, k + 1)]).rename_axis("asv_id") \
                .to_csv(OUT / f"{assay}_k{k}_reference_components.csv")
            np.savez_compressed(OUT / f"{assay}_k{k}_runs.npz", W=np.stack([r[1] for r in runs]), H=np.stack([r[2] for r in runs]),
                                err=errs, seed=np.array([r[0] for r in runs]))
            if k == pub_k:  # published nndsvda solution vs this k's random-init runs
                pc = pd.read_csv(pub_comp, index_col=0)
                pc = pc.loc[asvs] if set(asvs) <= set(pc.index) else None
                if pc is not None:
                    Hp = pc.to_numpy(float).T if pc.shape[1] == k else pc.to_numpy(float)
                    _, cs_ref = match(Hp, Hr)
                    best = np.array([match(Hp, r[2])[1] for r in runs])
                    for j in range(k):
                        orig_rows.append(dict(assay=assay, k=k, published_component=f"NMF{j + 1}",
                                              cos_to_reference=float(cs_ref[j]), median_cos_over_runs=float(np.median(best[:, j])),
                                              share_runs_ge_0p9=float(np.mean(best[:, j] >= 0.9))))
                else:
                    print(f"[{assay}] published components file does not cover these ASVs; skipped", flush=True)
            print(f"[{assay}] k={k}: cophenetic {coph:.3f}, dispersion {disp:.3f}, component cos median "
                  f"mean {med.mean():.3f} / min {med.min():.3f}, stable(≥0.9 in ≥90% runs) {int(np.sum(share >= 0.9))}/{k}", flush=True)
    pd.DataFrame(summ).to_csv(OUT / "nmf_stability_summary.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(OUT / "nmf_stability_components.csv", index=False)
    pd.DataFrame(orig_rows).to_csv(OUT / "nmf_stability_original_match.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
