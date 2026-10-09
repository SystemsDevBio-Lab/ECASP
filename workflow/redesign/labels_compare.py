#!/usr/bin/env python3
"""Compare transcript-based labels (round2/usage) with junction-read labels (round2/usage_reads): coverage, number of
alternative sites, and the split-half reliability ceiling of the main metric (sqrt of the Spearman-Brown reliability
of centred logit deviations between random cell halves), on training-split sites, training cell types, pairs with
>= MIN spanning reads in the full data and >= 1 in each half; for several MIN thresholds.
Usage: python labels_compare.py
"""
import json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
EPS = 0.02
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
train = ~ct.held_out.values; trs = (sites.split.values == "train")


def lg(r, nn):
    p = np.clip(r / np.maximum(nn, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


def dev(L, cov):
    return L - np.nanmean(np.where(cov, L, np.nan), 1, keepdims=True)


out = {}
for lab, half in (("usage", f"{R2}/diag/half_counts.npz"), ("usage_reads", f"{R2}/usage_reads/half_counts.npz")):
    z = np.load(f"{R2}/{lab}/counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    h = np.load(half); RA, NA, RB, NB = h["R"][:, 0].T, h["N"][:, 0].T, h["R"][:, 1].T, h["N"][:, 1].T
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    res = {"alternative_sites_30reads": int(((pooled >= EPS) & (pooled <= 1 - EPS) & ((N * train[None]).sum(1) >= 30)).sum())}
    for MIN in (30, 50, 100, 150):
        cov = (N >= MIN) & train[None]; ok = (cov.sum(1) >= 2) & trs
        alt = (pooled >= EPS) & (pooled <= 1 - EPS)
        for sub, rows in (("all", ok), ("alternative", ok & alt)):
            covh = cov & rows[:, None] & (NA >= 1) & (NB >= 1)
            oa, ob = dev(lg(RA, NA), covh), dev(lg(RB, NB), covh)
            sel = covh & np.isfinite(oa) & np.isfinite(ob)
            r = np.corrcoef(oa[sel], ob[sel])[0, 1]; rel = 2 * r / (1 + r)
            full = dev(lg(R, N), cov & rows[:, None])
            res[f"min{MIN}/{sub}"] = dict(pairs=int((cov & rows[:, None]).sum()), sites=int(rows.sum()), split_half_r=float(r),
                                         ceiling=float(np.sqrt(max(rel, 0))),
                                         deviation_sd=float(np.nanstd(full[cov & rows[:, None]])))
    out[lab] = res
print(json.dumps(out, indent=1))
json.dump(out, open(f"{R2}/usage_reads/labels_compare.json", "w"), indent=1)
