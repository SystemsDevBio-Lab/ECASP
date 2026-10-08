#!/usr/bin/env python3
"""CV correlation of averaged predictions. Usage: python ensemble_cv.py "<run glob 1>" "<run glob 2>" ...
Each glob selects *_pred.npy files (one per fold and seed); predictions for the same site are averaged."""
import glob, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t")
z = np.load(f"{R2}/usage/counts.npz", allow_pickle=True); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
R, N = z["site_reads"][:n].T, z["span_reads"][:n].T; held = ct.held_out.values; train = ~held
p = np.clip(R / np.maximum(N, 1), .02, .98); L = np.log(p / (1 - p)); cov = N >= 150; covt = cov & train[None]; ok = covt.sum(1) >= 2
obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
off = np.nanmean(np.where((N >= 30) & train[None], L, np.nan), 1, keepdims=True)
U = R / np.maximum(N, 1); obsU = U - np.nanmean(np.where(covt, U, np.nan), 1, keepdims=True)
for pat in sys.argv[1:]:
    files = sorted(glob.glob(f"{R2}/runs/{pat}_pred.npy"))
    P = np.zeros(R.shape, np.float64); c = np.zeros(len(R))
    for f in files:
        idx = np.load(f.replace("_pred.npy", "_idx.npy")); D = np.load(f).astype(np.float64)
        P[idx] += D; c[idx] += 1
    ev = c > 0; P[ev] /= c[ev][:, None]
    P = P - np.nanmean(np.where(covt, P, np.nan), 1, keepdims=True)
    PU = 1 / (1 + np.exp(-(off + P))); PU = PU - np.nanmean(np.where(covt, PU, np.nan), 1, keepdims=True)
    res = []
    for cols in (train, held):
        sel = cov & cols[None] & (ok & ev)[:, None]
        res += [np.corrcoef(obs[sel], P[sel])[0, 1], np.corrcoef(obsU[sel], PU[sel])[0, 1]]
    print(f"{pat:45s} files {len(files):3d} | training types logit {res[0]:.4f} usage {res[1]:.4f} | held-out logit {res[2]:.4f} usage {res[3]:.4f}")
