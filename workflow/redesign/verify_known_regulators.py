#!/usr/bin/env python3
"""Adversarial verification of explain_known*.py (positive controls and the MAP2 base rate).

Independent of attrib_lib: integrated gradients are taken by autograd through the full Deviation forward
(model(f, X_alpha)), centring and group averaging are applied as explicit weights over cell types.
Parts
  A  MAP2 chr2:209,696,351 G>T: reference base / strand checks; per seed and ensemble NOVA1 rank and sign of the
     alt-minus-ref attribution at the cryptic (209,696,349) and canonical (209,696,350) donors; predicted deltas.
  B  native neuron-covered sites (own selection, random subsample): NOVA1 top-10 rate, NOVA1 attribution vs predicted
     group effect, and site-specificity at matched ensemble sizes (same-seed different-site, different-seed same-site,
     different-seed different-site, 10-seed halves within and across sites).
  C  initialization: trained cond first layer vs its reconstructed init and vs another seed's init (control).
  D  data switch for PTBP2 ex10, TPM1 ex2, ACTN1 SM recomputed from raw counts.
Output: round2/explain/verify/verify_known_regulators.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2, MIN_MEAN, Deviation, load, logit_u  # noqa: E402

OUT = R2 / "explain/verify"; OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda:0"
STEPS = 32  # different from the analysed 64 on purpose
sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
C = len(ct)
held = ct.held_out.values
assert held.dtype == bool, held.dtype
train = ~held
e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
names = list(e["rbp_names"]); nr = len(names); kN = names.index("NOVA1")
assert X_cond.shape[1] == 2 * nr
chrom, split = sites.chrom.values, sites.split.values
fit = (split == "train") & ~np.isin(chrom, FOLDS[0])
mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
Xt = torch.as_tensor(X_cond, device=dev)
b = Xt[torch.as_tensor(train, device=dev)].mean(0, keepdim=True)
systems = ct.system.values
res = {}


def load_seed(seed):
    m = Deviation("film", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx).to(dev)
    m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
    return m


def ig_weighted(model, f, W, steps=STEPS):
    """f [B, 384] standardized features; W [B, C] cell-type weights. Returns IG of S_i = sum_c W_ic D(i, x_c) along the
    straight path from b, by autograd through the full model, RBP level [B, nr], plus S_i at X and at b."""
    f = torch.as_tensor(f, device=dev, dtype=torch.float32); W = torch.as_tensor(W, device=dev, dtype=torch.float32)
    acc = torch.zeros(f.shape[0], Xt.shape[1], device=dev, dtype=torch.float64)
    for a in (np.arange(steps) + 0.5) / steps:
        Xa = (b + float(a) * (Xt - b)).detach()

        def S(Xa_, fi, wi):
            return (model(fi[None], Xa_)[0] * wi).sum()
        g = torch.func.vmap(torch.func.grad(S), in_dims=(None, 0, 0))(Xa, f, W)  # [B, C, d]
        acc += (g.detach().double() * (Xt - b).double()[None]).sum(1) / steps
    with torch.no_grad():
        S1 = (model(f, Xt) * W).sum(1); S0 = (model(f, b.expand_as(Xt)) * W).sum(1)
    A = acc.cpu().numpy()
    return A[:, :nr] + A[:, nr:], S1.double().cpu().numpy(), S0.double().cpu().numpy()


def local_gxi(model, f, W):
    f = torch.as_tensor(f, device=dev, dtype=torch.float32); W = torch.as_tensor(W, device=dev, dtype=torch.float32)
    Xa = Xt.detach().clone()

    def S(Xa_, fi, wi):
        return (model(fi[None], Xa_)[0] * wi).sum()
    g = torch.func.vmap(torch.func.grad(S), in_dims=(None, 0, 0))(Xa, f, W)
    A = (g.detach().double() * (Xt - b).double()[None]).sum(1).cpu().numpy()
    return A[:, :nr] + A[:, nr:]


def rk(v, k):
    return int((np.abs(v) > np.abs(v[k])).sum()) + 1


# ---------------- Part A: MAP2 ----------------
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
CH, VPOS, DON, CRY = "chr2", 209696351, 209696350, 209696349
g = Genome({CH})
ref_base = "ACGTN"[g.seq[CH][VPOS - 1]]
ctx = "".join("ACGTN"[x] for x in g.seq[CH][DON - 3:DON + 6])  # 1-based DON-2 .. DON+6
srow = sites[(sites.chrom == CH) & (sites.pos.isin([CRY, DON]))]
res["map2_checks"] = dict(ref_base_at_variant=ref_base, seq_DONminus2_to_DONplus6=ctx,
                          site_rows=srow.to_dict(orient="records"),
                          cryptic_in_site_table=bool(((sites.chrom == CH) & (sites.pos == CRY)).any()))
print(res["map2_checks"], flush=True)
trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
wins = []
for site in (CRY, DON):
    w = g.windows([CH], [site], ["+"])[0].copy()
    assert w[WIN + (VPOS - site)] == "ACGT".index("G")
    wa = w.copy(); wa[WIN + (VPOS - site)] = "ACGT".index("T")
    wins += [w, wa]
with torch.no_grad():
    feats = trunk(torch.as_tensor(np.stack(wins), device=dev)).float().cpu().numpy()  # cry_ref, cry_alt, can_ref, can_alt
kdon = int(srow.index[srow.pos == DON][0])
res["map2_checks"]["canonical_ref_vs_stored_max_abs_std_units"] = float(np.abs(feats[2] - (F[kdon] - mu) / sd).max())
groupsA = {"neuron_all": systems == "neuron", "neuron_sensory_train": np.isin(systems, ["neuron", "sensory neuron"]) & train}
WA = {}
for gn, gm in groupsA.items():
    w = np.zeros(C); w[gm] += 1.0 / gm.sum(); w[train] -= 1.0 / train.sum()  # group mean minus training mean
    WA[gn] = np.tile(w, (4, 1))
A_map = {gn: [] for gn in groupsA}; S_map = {gn: [] for gn in groupsA}; LG_map = {gn: [] for gn in groupsA}; comp = []
for seed in range(1, 21):
    model = load_seed(seed)
    for gn in groupsA:
        A, S1, S0 = ig_weighted(model, feats, WA[gn])
        A_map[gn].append(A); S_map[gn].append(S1); LG_map[gn].append(local_gxi(model, feats, WA[gn]))
        comp.append(float(np.abs(A.sum(1) - (S1 - S0)).max()))
res["map2_ig_completeness_max_abs_err"] = max(comp)
outA = {}
for gn in groupsA:
    A = np.array(A_map[gn]); S = np.array(S_map[gn]); LG = np.array(LG_map[gn])  # [20, 4, nr], [20, 4]
    for lab, (i1, i0) in {"cryptic_alt_minus_ref": (1, 0), "canonical_alt_minus_ref": (3, 2), "cryptic_alt": (1, None)}.items():
        a = A[:, i1] - (A[:, i0] if i0 is not None else 0); s = S[:, i1] - (S[:, i0] if i0 is not None else 0)
        lg = LG[:, i1] - (LG[:, i0] if i0 is not None else 0)
        am = a.mean(0)
        outA[f"{gn}/{lab}"] = dict(pred_delta_mean=float(s.mean()), nova1_rank_abs=rk(am, kN), nova1_value=float(am[kN]),
                                   nova1_neg_seeds=int((a[:, kN] < 0).sum()), nova1_pos_seeds=int((a[:, kN] > 0).sum()),
                                   nova1_seed_ranks=[rk(x, kN) for x in a],
                                   half_spearman=float(spearmanr(a[:10].mean(0), a[10:].mean(0))[0]),
                                   local_gxi_nova1_rank=rk(lg.mean(0), kN),
                                   top5=[(names[j], round(float(am[j]), 5)) for j in np.argsort(-np.abs(am))[:5]])
        print(gn, lab, json.dumps({k: v for k, v in outA[f"{gn}/{lab}"].items() if k != "nova1_seed_ranks"}), flush=True)
res["map2"] = outA

# ---------------- Part B: native neuron sites ----------------
Gm = np.isin(systems, ["neuron", "sensory neuron"])
L = logit_u(R, N); cov = N >= MIN_MEAN; covt = cov & train[None]
pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
unfit = np.isin(chrom, ["chr1", "chr3", "chr5", "chr7", "chr9", "chr6", "chr11"] + FOLDS[0])
okB = unfit & (pooled >= 0.02) & (pooled <= 0.98) & ((cov & Gm[None]).sum(1) >= 2) & ((cov & ~Gm[None]).sum(1) >= 5) & (covt.sum(1) >= 3)
idxB = np.nonzero(okB)[0]
res["partB_n_selected"] = int(len(idxB))
rng = np.random.default_rng(7)
sub = np.sort(rng.choice(idxB, 1200, replace=False))
Fs = ((F[sub] - mu) / sd).astype(np.float32)
GT = Gm & train
W = np.zeros((len(sub), C))
W[:, GT] += 1.0 / GT.sum()
cw = covt[sub].astype(float); W -= cw / cw.sum(1, keepdims=True)
AB = np.zeros((20, len(sub), nr)); SB = np.zeros((20, len(sub))); S0B = np.zeros((20, len(sub)))
PE = np.zeros((20, len(sub)))  # predicted group-minus-others effect on covered cell types (as in sets.py)
for si, seed in enumerate(range(1, 21)):
    model = load_seed(seed)
    for s0 in range(0, len(sub), 300):
        A, S1, S0 = ig_weighted(model, Fs[s0:s0 + 300], W[s0:s0 + 300])
        AB[si, s0:s0 + 300] = A; SB[si, s0:s0 + 300] = S1; S0B[si, s0:s0 + 300] = S0
    with torch.no_grad():
        D = model(torch.as_tensor(Fs, device=dev), Xt).double().cpu().numpy()
    Dc = D - np.nanmean(np.where(covt[sub], D, np.nan), 1, keepdims=True)
    PE[si] = [Dc[k][cov[sub[k]] & Gm].mean() - Dc[k][cov[sub[k]] & ~Gm].mean() for k in range(len(sub))]
    print("seed", seed, "done", flush=True)
Ae = AB.mean(0)
ranks = np.argsort(np.argsort(-np.abs(Ae), 1), 1) + 1
seed_ranks = np.argsort(np.argsort(-np.abs(AB), 2), 2) + 1
pe = PE.mean(0)
r_eff = pearsonr(Ae[:, kN], pe)[0]
res["partB"] = dict(n_sub=int(len(sub)), completeness_max_err=float(np.abs(AB.sum(2) - (SB - S0B)).max()),
                    nova1_top10_ensemble=float(np.mean(ranks[:, kN] <= 10)), nova1_median_rank=float(np.median(ranks[:, kN])),
                    nova1_top10_single_seed=float(np.mean(seed_ranks[:, :, kN] <= 10)),
                    pearson_nova1_attr_vs_pred_effect=float(r_eff),
                    spearman_nova1_attr_vs_pred_effect=float(spearmanr(Ae[:, kN], pe)[0]))
# percentile of the MAP2 alt-minus-ref NOVA1 attribution among these native sites (neuron+sensory training group)
m2 = outA["neuron_sensory_train/cryptic_alt_minus_ref"]["nova1_value"]
res["partB"]["map2_cryptic_delta_nova1_abs_percentile"] = float(np.mean(np.abs(Ae[:, kN]) < abs(m2)))
res["partB"]["abs_pred_group_dev_percentile_of_map2_delta"] = float(np.mean(np.abs(SB.mean(0)) < abs(outA["neuron_sensory_train/cryptic_alt_minus_ref"]["pred_delta_mean"])))
# site-specificity at matched ensemble sizes, on the 300 largest predicted effects (as sets.py) and on a random 300
def sp(a, b_):
    return spearmanr(a, b_)[0]
for tag, sel in (("largest_pred_300", np.argsort(-np.abs(pe))[:300]), ("random_300", rng.choice(len(sub), 300, replace=False))):
    sg = np.sign(Ae[sel].sum(1))
    pairs = rng.choice(len(sel), (600, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]][:400]
    ss = rng.integers(0, 20, (len(pairs), 2)); ss[:, 1] = np.where(ss[:, 1] == ss[:, 0], (ss[:, 0] + 1) % 20, ss[:, 1])
    d = dict(
        ensemble20_between_site=np.mean([sp(Ae[sel[i]] * sg[i], Ae[sel[j]] * sg[j]) for i, j in pairs]),
        same_seed_between_site=np.mean([sp(AB[s, sel[i]] * sg[i], AB[s, sel[j]] * sg[j]) for (i, j), (s, _) in zip(pairs, ss)]),
        diff_seed_same_site=np.mean([sp(AB[s, sel[i]], AB[t, sel[i]]) for (i, _), (s, t) in zip(pairs, ss)]),
        diff_seed_between_site=np.mean([sp(AB[s, sel[i]] * sg[i], AB[t, sel[j]] * sg[j]) for (i, j), (s, t) in zip(pairs, ss)]),
        half10_same_site=np.median([sp(AB[:10, sel[i]].mean(0), AB[10:, sel[i]].mean(0)) for i in range(100)]),
        half10_between_site_cross_halves=np.median([sp(AB[:10, sel[i]].mean(0) * sg[i], AB[10:, sel[j]].mean(0) * sg[j]) for i, j in pairs[:200]]),
        half10_between_site_same_half=np.median([sp(AB[:10, sel[i]].mean(0) * sg[i], AB[:10, sel[j]].mean(0) * sg[j]) for i, j in pairs[:200]]))
    res["partB"][f"specificity_{tag}"] = {k: float(v) for k, v in d.items()}
    print(tag, json.dumps(res["partB"][f"specificity_{tag}"]), flush=True)
print(json.dumps({k: v for k, v in res["partB"].items() if not k.startswith("specificity")}), flush=True)

# ---------------- Part C: initialization ----------------
inits = {}
for seed in range(1, 21):
    torch.manual_seed(seed)
    m0 = Deviation("film", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx)
    inits[seed] = m0.cond[1].weight.detach().numpy().ravel()
trained = {s: torch.load(R2 / f"runs/film_embed_fold0_seed{s}_v2.pt", map_location="cpu")["cond.1.weight"].numpy().ravel() for s in range(1, 21)}
res["partC"] = dict(
    corr_trained_vs_own_init=[float(np.corrcoef(trained[s], inits[s])[0, 1]) for s in range(1, 21)],
    corr_trained_vs_other_seed_init=[float(np.corrcoef(trained[s], inits[s % 20 + 1])[0, 1]) for s in range(1, 21)],
    corr_trained_vs_other_trained=[float(np.corrcoef(trained[s], trained[s % 20 + 1])[0, 1]) for s in range(1, 21)],
    rel_change=[float(np.linalg.norm(trained[s] - inits[s]) / np.linalg.norm(inits[s])) for s in range(1, 21)],
    best_epochs=[json.loads((R2 / f"runs/film_embed_fold0_seed{s}_v2.json").read_text())["best_epoch"] for s in range(1, 21)])
print({k: (min(v), max(v)) for k, v in res["partC"].items()}, flush=True)

# ---------------- Part D: data switches from raw counts ----------------
zct = e["z"][:C]
cases = {"PTBP2_ex10": ("ENSG00000117569", (96806419, 96806452), ["neuron", "sensory neuron"], "PTBP1", -1),
         "TPM1_ex2SM": ("ENSG00000140416", (63043706, 63043831), ["splanchnic LPM"], "RBPMS", +1),
         "ACTN1_SM": ("ENSG00000072110", (68878458, 68878523), ["splanchnic LPM"], "RBPMS", +1),
         "DLG4_ex18": ("ENSG00000132535", (7193483, 7193584), ["neuron", "sensory neuron"], "PTBP1", -1)}
outD = {}
for cid, (gid, ex, grp, reg, d) in cases.items():
    S = sites[(sites.gene == gid)]
    st = S.strand.values[0]
    acc_pos = ex[0] if st == "+" else ex[1]; don_pos = ex[1] if st == "+" else ex[0]
    ia = S.index[(S.type == "acceptor") & (S.pos == acc_pos)]; idn = S.index[(S.type == "donor") & (S.pos == don_pos)]
    i = int(ia[0])
    c_ = N[i] >= 30; ct_ = c_ & train
    ob = L[i] - L[i][ct_].mean()
    gm = np.isin(systems, grp)
    E = d * np.sign(zct[gm & train, names.index(reg)].mean())
    a_, b2 = ob[c_ & gm], ob[c_ & ~gm]
    p = mannwhitneyu(a_, b2, alternative="greater" if E > 0 else "less").pvalue
    # the donor of the same exon (should move with the acceptor if the exon is a cassette / MXE)
    eff_don = None
    if len(idn):
        j = int(idn[0]); cj = N[j] >= 30; obj = L[j] - L[j][cj & train].mean()
        eff_don = float(obj[cj & gm].mean() - obj[cj & ~gm].mean())
    outD[cid] = dict(strand=st, site_index=i, chrom=sites.chrom.values[i], split=split[i], expected_sign=int(E),
                     effect=float(a_.mean() - b2.mean()), p=float(p), n_group=int(len(a_)), n_other=int(len(b2)),
                     usage_group=float(R[i][c_ & gm].sum() / N[i][c_ & gm].sum()), usage_other=float(R[i][c_ & ~gm].sum() / N[i][c_ & ~gm].sum()),
                     donor_same_exon_effect=eff_don)
    print(cid, outD[cid], flush=True)
res["partD"] = outD
(OUT / "verify_known_regulators.json").write_text(json.dumps(res, indent=1, default=str))
print("written", OUT / "verify_known_regulators.json")
