#!/usr/bin/env python3
"""Where does the reliable cell-type variation of each label set live? Per event class (diag/site_classes.tsv):
share of observed deviation variance, split-half ceiling, and CV correlation of given runs (5 folds, seed 1), on
training-split sites, training cell types, pairs >= MIN reads.
Usage: python labels_by_class.py <labels> <MIN> <run_pattern> [<run_pattern> ...]   (pattern like film_embed_fold?_seed1_rl)
"""
import glob, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"; EPS = 0.02
lab, MIN, pats = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); cls = pd.read_csv(f"{R2}/diag/site_classes.tsv", sep="\t").event_class.values
ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct); train = ~ct.held_out.values
z = np.load(f"{R2}/{lab}/counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
hf = f"{R2}/diag/half_counts.npz" if lab == "usage" else f"{R2}/{lab}/half_counts.npz"
h = np.load(hf); RA, NA, RB, NB = h["R"][:, 0].T, h["N"][:, 0].T, h["R"][:, 1].T, h["N"][:, 1].T
lg = lambda r, nn: np.log(np.clip(r / np.maximum(nn, 1), EPS, 1 - EPS) / (1 - np.clip(r / np.maximum(nn, 1), EPS, 1 - EPS)))  # noqa: E731
dev = lambda L, cov: L - np.nanmean(np.where(cov, L, np.nan), 1, keepdims=True)  # noqa: E731
cov = (N >= MIN) & train[None]; ok = (cov.sum(1) >= 2) & (sites.split.values == "train")
obs = dev(lg(R, N), cov); covh = cov & (NA >= 1) & (NB >= 1)
oa, ob = dev(lg(RA, NA), covh), dev(lg(RB, NB), covh)
preds = {}
for p in pats:
    P = np.full(R.shape, np.nan, np.float32)
    for f in glob.glob(f"{R2}/runs/{p}_pred.npy"):
        idx = np.load(f.replace("_pred.npy", "_idx.npy")); P[idx] = np.load(f).astype(np.float32)
    preds[p] = dev(P, cov)
ev = np.isfinite(list(preds.values())[0]).all(1) if preds else np.ones(len(R), bool)
rows = []
for c in ["all", "internal", "first_exon_donor", "last_exon_acceptor", "mixed"]:
    m = ok & ev & ((cls == c) if c != "all" else True); sel = cov & m[:, None]; hs = sel & covh
    r = np.corrcoef(oa[hs], ob[hs])[0, 1]; rel = 2 * r / (1 + r)
    row = dict(event_class=c, sites=int(m.sum()), pairs=int(sel.sum()), variance=float((obs[sel] ** 2).sum()), ceiling=float(np.sqrt(max(rel, 0))))
    for p in pats:
        row[p] = float(np.corrcoef(obs[sel], preds[p][sel])[0, 1])
    rows.append(row)
df = pd.DataFrame(rows); df["variance"] /= df.variance.iloc[0]
pd.set_option("display.width", 250); print(df.round(4).to_string(index=False))
