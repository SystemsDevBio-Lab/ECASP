#!/usr/bin/env python3
"""Verification, part 2.
  E  variant-level null for the MAP2 claim: random single-nucleotide changes within +-10 nt of native donors (alternative,
     neuron-covered, on chromosomes no fold-0 model fitted); for each, the alt-minus-ref change of the predicted centred
     deviation in neuron + sensory-neuron training cell types (centred on all training cell types, as for MAP2) and its
     integrated-gradient attribution (20 fold-0 seeds, autograd through the full model). How often is NOVA1 rank 1 /
     top 10 for a variant delta, overall and among deltas of MAP2's size?
  F  DLG4: the canonical 110-nt exon 18 (chr17:7,191,893-7,192,002, exon 18 of ENST00000302955/ENST00000399506) against
     the 102-nt exon used in explain_known.py; data switch in neurons and fold-2 PTBP1 attribution.
Output: round2/explain/verify/verify_known_regulators_snv.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu, pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2, MIN_MEAN, Deviation, load, logit_u  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

OUT = R2 / "explain/verify"
dev = "cuda:0"; STEPS = 32
sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
C = len(ct); train = ~ct.held_out.values; systems = ct.system.values
e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"]); nr = len(names)
kN, kP = names.index("NOVA1"), names.index("PTBP1")
chrom, split = sites.chrom.values, sites.split.values
Xt = torch.as_tensor(X_cond, device=dev); b = Xt[torch.as_tensor(train, device=dev)].mean(0, keepdim=True)
Gm = np.isin(systems, ["neuron", "sensory neuron"])
L = logit_u(R, N); cov = N >= MIN_MEAN; covt = cov & train[None]
res = {}


def musd(fold):
    fit = (split == "train") & ~np.isin(chrom, FOLDS[fold])
    return F[fit].mean(0), F[fit].std(0) + 1e-6


def load_model(fold, seed):
    m = Deviation("film", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx).to(dev)
    m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold{fold}_seed{seed}_v2.pt", map_location=dev)); m.eval()
    return m


def ig_weighted(model, f, W, steps=STEPS):
    f = torch.as_tensor(f, device=dev, dtype=torch.float32); W = torch.as_tensor(W, device=dev, dtype=torch.float32)
    acc = torch.zeros(f.shape[0], Xt.shape[1], device=dev, dtype=torch.float64)
    for a in (np.arange(steps) + 0.5) / steps:
        Xa = (b + float(a) * (Xt - b)).detach()

        def S(Xa_, fi, wi):
            return (model(fi[None], Xa_)[0] * wi).sum()
        g = torch.func.vmap(torch.func.grad(S), in_dims=(None, 0, 0))(Xa, f, W)
        acc += (g.detach().double() * (Xt - b).double()[None]).sum(1) / steps
    with torch.no_grad():
        S1 = (model(f, Xt) * W).sum(1)
    A = acc.cpu().numpy()
    return A[:, :nr] + A[:, nr:], S1.double().cpu().numpy()


def rk(v, k):
    return int((np.abs(v) > np.abs(v[k])).sum()) + 1


# ---------------- E: random-SNV null ----------------
unfit_ch = ["chr1", "chr3", "chr5", "chr7", "chr9", "chr6", "chr11"] + FOLDS[0]
pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
ok = (np.isin(chrom, unfit_ch) & (sites.type.values == "donor") & (pooled >= 0.02) & (pooled <= 0.98)
      & ((cov & Gm[None]).sum(1) >= 2) & ((cov & ~Gm[None]).sum(1) >= 5) & (covt.sum(1) >= 3))
rng = np.random.default_rng(11)
don = np.sort(rng.choice(np.nonzero(ok)[0], 150, replace=False))
mu0, sd0 = musd(0)
g = Genome(set(chrom[don]) | {"chr2"})
trunk = TrunkFeatures(0, mu0.astype(np.float32), sd0.astype(np.float32)).to(dev).eval()
refw = g.windows(chrom[don], sites.pos.values[don], sites.strand.values[don])
wins, meta = [], []
for k in range(len(don)):
    for _ in range(3):
        o = int(rng.integers(-10, 11))
        w = refw[k].copy(); cur = w[WIN + o]
        if cur == 4:
            continue
        w[WIN + o] = rng.choice([x for x in range(4) if x != cur])
        wins.append(w); meta.append((k, o))
# MAP2 variant at its cryptic donor, as a reference point
mw = g.windows(["chr2"], [209696349], ["+"])[0]; mwa = mw.copy(); mwa[WIN + 2] = 3
feats_ref, feats_alt = [], []
with torch.no_grad():
    for s0 in range(0, len(don), 32):
        feats_ref.append(trunk(torch.as_tensor(refw[s0:s0 + 32], device=dev)).float().cpu().numpy())
    for s0 in range(0, len(wins), 32):
        feats_alt.append(trunk(torch.as_tensor(np.stack(wins[s0:s0 + 32]), device=dev)).float().cpu().numpy())
    fm = trunk(torch.as_tensor(np.stack([mw, mwa]), device=dev)).float().cpu().numpy()
Fr = np.concatenate(feats_ref); Fa = np.concatenate(feats_alt)
res["E_ref_feature_vs_stored_max_abs"] = float(np.abs(Fr - (F[don] - mu0) / sd0).max())
res["E_ref_feature_vs_stored_median_abs"] = float(np.median(np.abs(Fr - (F[don] - mu0) / sd0)))
fr_idx = np.array([m[0] for m in meta])
allf = np.concatenate([Fr, Fa, fm]).astype(np.float32)
w = np.zeros(C); w[Gm & train] += 1.0 / (Gm & train).sum(); w[train] -= 1.0 / train.sum()
Wall = np.tile(w, (len(allf), 1))
AS = np.zeros((20, len(allf), nr)); SS = np.zeros((20, len(allf)))
for si, seed in enumerate(range(1, 21)):
    model = load_model(0, seed)
    for s0 in range(0, len(allf), 300):
        A, S1 = ig_weighted(model, allf[s0:s0 + 300], Wall[s0:s0 + 300])
        AS[si, s0:s0 + 300] = A; SS[si, s0:s0 + 300] = S1
    print("seed", seed, flush=True)
nref = len(Fr); nalt = len(Fa)
dA = AS[:, nref:nref + nalt] - AS[:, fr_idx]           # [20, nalt, nr]
dS = SS[:, nref:nref + nalt] - SS[:, fr_idx]           # [20, nalt]
mA = AS[:, -1] - AS[:, -2]; mS = SS[:, -1] - SS[:, -2]
dAe, dSe = dA.mean(0), dS.mean(0)
ranksN = np.array([rk(v, kN) for v in dAe])
negN_seeds = np.array([(np.sign(dA[:, i, kN]) == np.sign(dAe[i, kN])).sum() for i in range(nalt)])
ab = np.abs(dSe)
bins = {"all": ab >= 0, "abs_delta_ge_0.01": ab >= 0.01, "abs_delta_0.02_to_0.05": (ab >= 0.02) & (ab <= 0.05), "abs_delta_ge_0.02": ab >= 0.02}
outE = dict(n_donors=int(len(don)), n_snvs=int(nalt),
            map2_check=dict(pred_delta=float(mS.mean()), nova1_rank=rk(mA.mean(0), kN), nova1_seed_agree=int((np.sign(mA[:, kN]) == np.sign(mA.mean(0)[kN])).sum())),
            abs_delta_quantiles=[float(x) for x in np.quantile(ab, [0.1, 0.25, 0.5, 0.75, 0.9])],
            map2_abs_delta_percentile_among_snvs=float(np.mean(ab < abs(mS.mean()))),
            pearson_nova1_delta_attr_vs_delta=float(pearsonr(dAe[:, kN], dSe)[0]),
            nova1_sign_matches_delta_sign=float(np.mean(np.sign(dAe[:, kN]) == np.sign(dSe))))
for nm, mk in bins.items():
    outE[nm] = dict(n=int(mk.sum()), nova1_rank1=float(np.mean(ranksN[mk] == 1)), nova1_top10=float(np.mean(ranksN[mk] <= 10)),
                    nova1_rank1_and_ge18_seeds_agree=float(np.mean((ranksN[mk] == 1) & (negN_seeds[mk] >= 18))),
                    median_nova1_rank=float(np.median(ranksN[mk])))
res["E"] = outE
print(json.dumps(outE, indent=1), flush=True)

# ---------------- F: DLG4 exon choice ----------------
outF = {}
mu2, sd2 = musd(2)
for lab, (acc, ln) in {"used_102nt_exon": (7193584, 102), "canonical_exon18_110nt": (7192002, 110)}.items():
    q = sites.index[(sites.gene == "ENSG00000132535") & (sites.type == "acceptor") & (sites.pos == acc)]
    if not len(q):
        outF[lab] = "acceptor not in site table"; continue
    i = int(q[0]); c_ = cov[i]; ob = L[i] - L[i][c_ & train].mean()
    a_, b_ = ob[c_ & Gm], ob[c_ & ~Gm]
    d = dict(length=ln, length_mod3=ln % 3, chrom=chrom[i], covered=int(c_.sum()), group_covered=int(len(a_)),
             usage_group=float(R[i][c_ & Gm].sum() / max(N[i][c_ & Gm].sum(), 1)), usage_other=float(R[i][c_ & ~Gm].sum() / max(N[i][c_ & ~Gm].sum(), 1)))
    if len(a_) >= 2 and len(b_) >= 5:
        d.update(effect=float(a_.mean() - b_.mean()), p_up=float(mannwhitneyu(a_, b_, alternative="greater").pvalue))
    if (c_ & train).sum() >= 3:
        fi = ((F[i] - mu2) / sd2).astype(np.float32)[None]
        ww = np.zeros(C); ww[Gm & train] += 1.0 / (Gm & train).sum(); ww[c_ & train] -= 1.0 / (c_ & train).sum()
        As, Dc = [], []
        for seed in (1, 2, 3):
            model = load_model(2, seed)
            A, _ = ig_weighted(model, fi, ww[None]); As.append(A[0])
            with torch.no_grad():
                D = model(torch.as_tensor(fi, device=dev), Xt)[0].double().cpu().numpy()
            Dc.append(D - D[c_ & train].mean())
        As = np.array(As); Am = As.mean(0); Dm = np.mean(Dc, 0)
        cidx = np.nonzero(c_)[0]
        d.update(pred_obs_r=float(pearsonr(ob[cidx], Dm[cidx])[0]),
                 pred_effect=float(Dm[c_ & Gm].mean() - Dm[c_ & ~Gm].mean()),
                 ptbp1_rank=rk(Am, kP), ptbp1_value=float(Am[kP]), ptbp1_seed_ranks=[rk(x, kP) for x in As],
                 nova1_rank=rk(Am, kN), top5=[(names[j], round(float(Am[j]), 4)) for j in np.argsort(-np.abs(Am))[:5]])
    outF[lab] = d
    print(lab, json.dumps(d), flush=True)
res["F_DLG4"] = outF
(OUT / "verify_known_regulators_snv.json").write_text(json.dumps(res, indent=1, default=str))
print("written")
