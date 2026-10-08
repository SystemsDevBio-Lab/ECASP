#!/usr/bin/env python3
"""Per-site pattern accuracy on strongly and reproducibly cell-type-regulated sites (secondary analysis).
Sites: >= 10 covered training cell types (>= 150 spanning reads), usage range >= 0.2 over them, and split-half
(random cell halves) correlation of the deviation pattern >= 0.7. For each site: Pearson correlation across its
covered training cell types between predicted and observed deviations. Reports median and fraction > 0.5, per model.
Usage: python pattern_eval.py "<run glob>" ...   (same globs as ensemble_cv.py; CV runs on training chromosomes)"""
import glob, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); cls = pd.read_csv(f"{R2}/diag/site_classes.tsv", sep="\t").event_class.values
z = np.load(f"{R2}/usage/counts.npz", allow_pickle=True); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
R, N = z["site_reads"][:n].T, z["span_reads"][:n].T; train = ~ct.held_out.values
h = np.load(f"{R2}/diag/half_counts.npz"); RA, NA, RB, NB = h["R"][:, 0].T, h["N"][:, 0].T, h["R"][:, 1].T, h["N"][:, 1].T
lg = lambda r, nn: np.log(np.clip(r / np.maximum(nn, 1), .02, .98) / (1 - np.clip(r / np.maximum(nn, 1), .02, .98)))
cov = (N >= 150) & train[None]
def centred(Lm):
    return Lm - np.nanmean(np.where(cov, Lm, np.nan), 1, keepdims=True)
obs, oa, ob = centred(lg(R, N)), centred(lg(RA, NA)), centred(lg(RB, NB))
u = np.where(cov, R / np.maximum(N, 1), np.nan); rng_u = np.nanmax(u, 1) - np.nanmin(u, 1)
def rowcorr(a, b, m):
    a = np.where(m, a, np.nan); b = np.where(m, b, np.nan)
    a = a - np.nanmean(a, 1, keepdims=True); b = b - np.nanmean(b, 1, keepdims=True)
    return np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
rel = rowcorr(oa, ob, cov & (NA >= 1) & (NB >= 1))
strong = (cov.sum(1) >= 10) & (rng_u >= 0.2) & (rel >= 0.7) & (sites.split.values == "train")
print("strong reproducible training-chromosome sites:", int(strong.sum()), pd.Series(cls[strong]).value_counts().to_dict())
for pat in sys.argv[1:]:
    P = np.zeros(R.shape); c = np.zeros(len(R))
    for f in glob.glob(f"{R2}/runs/{pat}_pred.npy"):
        idx = np.load(f.replace("_pred.npy", "_idx.npy")); P[idx] += np.load(f).astype(float); c[idx] += 1
    ev = c > 0; P[ev] /= c[ev][:, None]
    r = rowcorr(obs, P, cov)[strong & ev]
    print(f"{pat:45s} sites {len(r):5d} | median pattern correlation {np.median(r):.3f} | fraction > 0.5: {np.mean(r > 0.5):.3f} | fraction > 0: {np.mean(r > 0):.3f}")
