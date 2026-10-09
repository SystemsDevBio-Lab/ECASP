#!/usr/bin/env python3
"""Verifier: recompute data-level own-motif Welch t values and the raw diagonal specificity with independent code."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import ttest_ind
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2

sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
tr = ~ct.held_out.values
Rt, Nt = R[:, tr].astype(np.float64), N[:, tr].astype(np.float64)
pooled = Rt.sum(1) / np.maximum(Nt.sum(1), 1)
cov = (Nt >= 150).sum(1)
sel = np.nonzero((sites.split.values == "train") & (pooled >= 0.02) & (pooled <= 0.98) & (cov >= 10))[0]
print("sites", len(sel), (sites.type.values[sel] == "donor").sum())
e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"]); z = e["z"][:145][tr].astype(np.float64)
mrbps = [l.strip() for l in open(R2 / "embed/motif_rbps.txt") if l.strip()]
# per-site correlation, loop-free but different formulation: centre within covered set explicitly per site
r_, n_ = Rt[sel], Nt[sel]
u = np.clip(r_ / np.maximum(n_, 1), 0.02, 0.98); Lg = np.log(u / (1 - u)); Wm = n_ >= 150
C = np.full((len(sel), len(mrbps)), np.nan)
mi = [names.index(r) for r in mrbps]
for s in range(len(sel)):
    w = Wm[s]; y = Lg[s, w] - Lg[s, w].mean(); Z = z[w][:, mi]; Z = Z - Z.mean(0)
    C[s] = (y @ Z) / np.sqrt((y @ y) * (Z ** 2).sum(0))
dens = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[sel]).astype(np.float32)
types = sites.type.values[sel]
REG = ["-400..-101", "-100..-21", "-20..+20", "+21..+100", "+101..+400"]
def groups(t, k, j):
    rows = types == t; d = dens[rows, j, k]
    q90, q25 = np.quantile(d, 0.9), np.quantile(d, 0.25)
    hi = (d > 0) & (d >= q90) & (d > q25); lo = d <= q25
    return rows, hi, lo
out = {}
for rbp, t, k in [("HNRNPH2", "acceptor", 1), ("NOVA1", "donor", 4), ("NOVA1", "donor", 1), ("SRSF5", "donor", 3), ("KHSRP", "acceptor", 2), ("RBFOX2", "donor", 4), ("QKI", "donor", 3)]:
    j = mrbps.index(rbp); rows, hi, lo = groups(t, k, j)
    v = C[rows, j]
    tt = ttest_ind(v[hi], v[lo], equal_var=False)
    out[f"{rbp} {t} {REG[k]}"] = dict(t=float(tt.statistic), n_hi=int(hi.sum()), n_lo=int(lo.sum()))
    print(rbp, t, REG[k], out[f"{rbp} {t} {REG[k]}"], flush=True)
# raw diagonal mean motif percentile over all 10 (type, region), my own implementation, without the >=0.8 profile-correlation family rule
# (paralog families only) and with it, to see sensitivity
P = len(mrbps)
def tmat(t, k):
    rows = types == t; T = np.full((P, P), np.nan)
    V = C[rows]
    for m in range(P):
        d = dens[rows, m, k]; q90, q25 = np.quantile(d, 0.9), np.quantile(d, 0.25)
        hi = (d > 0) & (d >= q90) & (d > q25); lo = d <= q25
        if hi.sum() < 30 or lo.sum() < 30:
            continue
        a, b = V[hi], V[lo]
        T[m] = (a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    return T
dz = np.load(R2 / "explain/motif/data_level.npz", allow_pickle=True)
fam = dz["family"]
pct_all = []
maxdiff = []
for t in ("donor", "acceptor"):
    for k in range(5):
        T = tmat(t, k)
        Tref = dz[f"raw_{t}_{k}_t"]
        maxdiff.append(float(np.nanmax(np.abs(T - Tref))))
        Dm = np.abs(T - np.nanmean(T, 1, keepdims=True) - np.nanmean(T, 0, keepdims=True) + np.nanmean(T))
        pc = np.full(P, np.nan)
        for r in range(P):
            comp = ~fam[:, r] & np.isfinite(Dm[:, r])
            if comp.sum() >= 10 and np.isfinite(Dm[r, r]):
                pc[r] = (Dm[comp, r] >= Dm[r, r]).mean()
        pct_all.append(pc)
pct_all = np.array(pct_all)
out["max_abs_diff_tmatrix_vs_explain"] = maxdiff
out["mean_diag_motif_percentile_over_combos"] = float(np.nanmean(np.nanmean(pct_all, 0)))
out["mean_best_over_combos"] = float(np.nanmean(np.nanmin(pct_all, 0)))
print(json.dumps(out, indent=1))
json.dump(out, open(R2 / "explain/verify/verify_motif_grounding_data.json", "w"), indent=1)
