#!/usr/bin/env python3
"""Per event class: share of observed deviation variance, CV correlation of models, and the ceiling (sqrt of the
Spearman-Brown reliability from random cell halves), all on CV evaluation sites (training chromosomes) and pairs with
>= 150 spanning reads. Usage: python diag_report.py <run_tag> <design_inputs> [<design_inputs> ...]"""
import glob, json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
EPS = 0.02
tag, designs = sys.argv[1], sys.argv[2:]
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); cls = pd.read_csv(f"{R2}/diag/site_classes.tsv", sep="\t").event_class.values
z = np.load(f"{R2}/usage/counts.npz", allow_pickle=True); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
h = np.load(f"{R2}/diag/half_counts.npz"); RA, NA = h["R"][:, 0].T, h["N"][:, 0].T; RB, NB = h["R"][:, 1].T, h["N"][:, 1].T
train = ~ct.held_out.values
def lg(r, nn):
    p = np.clip(r / np.maximum(nn, 1), EPS, 1 - EPS); return np.log(p / (1 - p))
def dev(L, cov):
    return L - np.nanmean(np.where(cov, L, np.nan), 1, keepdims=True)
cov = N >= 150; covt = cov & train[None]; ok = covt.sum(1) >= 2
obs = dev(lg(R, N), covt)
covh = covt & (NA >= 1) & (NB >= 1)
oa, ob = dev(lg(RA, NA), covh), dev(lg(RB, NB), covh)
preds = {}
for d in designs:
    P = np.full(R.shape, np.nan, np.float32); cnt = np.zeros(len(R))
    for f in glob.glob(f"{R2}/runs/{d}_fold[0-4]_seed*_{tag}_pred.npy"):
        idx = np.load(f.replace("_pred.npy", "_idx.npy")); D = np.load(f).astype(np.float32)
        P[idx] = np.where(np.isnan(P[idx]), 0, P[idx]) + D; cnt[idx] += 1
    P = P / np.maximum(cnt, 1)[:, None]
    preds[d] = dev(P, covt)
ev = np.isfinite(preds[designs[0]]).all(1)  # CV evaluation sites
rows = []
for c in ["all", "internal", "first_exon_donor", "last_exon_acceptor", "mixed"]:
    m = ev & ok & ((cls == c) if c != "all" else True)
    sel = covt & m[:, None]
    hs = sel & covh
    r_half = np.corrcoef(oa[hs], ob[hs])[0, 1]; rel = 2 * r_half / (1 + r_half)
    row = dict(event_class=c, sites=int(m.sum()), pairs=int(sel.sum()), share_of_deviation_variance=float((obs[sel] ** 2).sum()),
               ceiling=float(np.sqrt(max(rel, 0))))
    for d in designs:
        row[d] = float(np.corrcoef(obs[sel], preds[d][sel])[0, 1])
    rows.append(row)
df = pd.DataFrame(rows); tot = df.share_of_deviation_variance.iloc[0]; df["share_of_deviation_variance"] /= tot
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))
