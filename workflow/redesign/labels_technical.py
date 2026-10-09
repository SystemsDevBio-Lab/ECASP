#!/usr/bin/env python3
"""Is the cell-type-wide shift of the transcript-based labels technical?
Per training cell type:
  shift           mean over alternative sites (>= 150 spanning reads) of the centred logit deviation (old labels)
  completeness    reads that inform splice decisions (junction labels, summed span reads over sites) divided by
                  transcript-assigned reads spanning the same sites (old labels): how much of what is assigned was
                  actually seen at the sites
  n_cells, n_embryos, system
Reports Spearman correlations of the shift with completeness (and with the same shift computed on junction labels).
Usage: python labels_technical.py
"""
import json, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
EPS = 0.02
ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct); train = ~ct.held_out.values
def lab(name):
    z = np.load(f"{R2}/{name}/counts.npz", allow_pickle=True); return z["site_reads"][:n].T, z["span_reads"][:n].T
Ro, No = lab("usage"); Rn, Nn = lab("usage_reads")
def shift(R, N, MIN=150):
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS); L = np.log(p / (1 - p))
    cov = (N >= MIN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS) & (cov.sum(1) >= 2)
    D = L - np.nanmean(np.where(cov, L, np.nan), 1, keepdims=True)
    return np.nanmean(np.where(cov & alt[:, None], D, np.nan), 0)
s_old, s_new = shift(Ro, No), shift(Rn, Nn)
both = (No > 0) & (Nn > 0)
complete = (Nn * both).sum(0) / np.maximum((No * both).sum(0), 1)
tr = train
res = {"spearman_shift_old_vs_completeness": float(spearmanr(s_old[tr], complete[tr])[0]),
       "spearman_shift_new_vs_completeness": float(spearmanr(s_new[tr], complete[tr])[0]),
       "spearman_shift_old_vs_shift_new": float(spearmanr(s_old[tr], s_new[tr])[0]),
       "spearman_shift_old_vs_log_cells": float(spearmanr(s_old[tr], np.log(ct.n_cells.values[tr]))[0]),
       "sd_shift_old": float(np.nanstd(s_old[tr])), "sd_shift_new": float(np.nanstd(s_new[tr])),
       "completeness_range": [float(complete[tr].min()), float(np.median(complete[tr])), float(complete[tr].max())]}
df = pd.DataFrame({"cell_type": ct.cell_type, "system": ct.system, "shift_old": s_old, "shift_new": s_new, "completeness": complete, "n_cells": ct.n_cells})
print(json.dumps(res, indent=1))
print(df[tr].sort_values("shift_old").iloc[list(range(6)) + list(range(-6, 0))].round(3).to_string(index=False))
print(df[tr].groupby("system")[["shift_old", "shift_new", "completeness"]].mean().round(3).to_string())
