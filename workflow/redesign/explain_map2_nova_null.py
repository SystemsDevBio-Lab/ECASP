#!/usr/bin/env python3
"""Is the NOVA attribution of the MAP2 variant specific to MAP2? Null distributions from in-silico variants.

Target (as in explain_map2_nova.py): the variant-induced change of the centred deviation in neuron training cell types,
attributed over the condition with integrated gradients from the mean training condition (fold-0 seeds 1-20, which
never saw chr2/13/20). Per variant: ensemble rank of NOVA1 / NOVA2 by absolute contribution, the number of seeds with
either in the top 10 by absolute contribution, and the number of seeds where NOVA1's contribution is negative.
Null sets (fold-0 held-out chromosomes, alternative sites covered in >= 2 training cell types):
  donor_plus1  400 random donors: intron +1 G>T (the MAP2 variant class); target at the donor and at the position one
               nucleotide upstream (the MAP2 cryptic donor sits there)
  random_snv   400 random alternative sites (donors and acceptors): a random substitution 3-50 nt from the site,
               target at the site
Also lists the RBPs with the largest |z - mean| in neuron cell types (attribution scales with it).
Usage: python explain_map2_nova_null.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2, MIN_MEAN, EPS  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
import attrib_lib as al  # noqa: E402

OUT = R2 / "explain/nova_family"


def mutate(w, site, strand, vpos, base):
    w = w.copy(); k = vpos - site + WIN if strand == "+" else site - vpos + WIN
    w[k] = base
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--n", type=int, default=400); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; rng = np.random.default_rng(7)
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values; tr = np.nonzero(train)[0]
    held_chr = ["chr2", "chr13", "chr20"]
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, held_chr)
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    covm = (N >= MIN_MEAN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    ok = (sites.split.values == "train") & np.isin(sites.chrom.values, held_chr) & (covm.sum(1) >= 2) & (pooled >= EPS) & (pooled <= 1 - EPS)
    g = Genome(set(held_chr)); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); n = len(rbp)
    i1, i2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    neuron = np.nonzero((ct.system.values == "neuron") & train)[0]
    base = X[train].mean(0)
    dz = al.rbp_level(np.abs(X[neuron] - base).mean(0)[None], n)[0]  # rough scale: |system| + |cell type - system| parts
    zn = e["z"][neuron].mean(0)
    order = np.argsort(-np.abs(zn))
    scale = {"top_neuron_abs_z": [(rbp[j], round(float(zn[j]), 2)) for j in order[:15]],
             "NOVA1_rank_abs_z": int(np.nonzero(order == i1)[0][0]) + 1, "NOVA2_rank_abs_z": int(np.nonzero(order == i2)[0][0]) + 1}
    print(scale, flush=True)
    # variants: list of (site index for windows, target position, variant position, alt base code on transcript strand, set)
    var = []
    don = np.nonzero(ok & (sites.type.values == "donor"))[0]
    for i in rng.choice(don, args.n, replace=False):
        p, s = int(sites.pos.values[i]), sites.strand.values[i]
        vpos = p + 1 if s == "+" else p - 1
        up1 = p - 1 if s == "+" else p + 1
        var.append((i, p, vpos, 3, "donor_plus1_at_donor"))
        var.append((i, up1, vpos, 3, "donor_plus1_at_upstream1"))
    alt_sites = np.nonzero(ok)[0]
    for i in rng.choice(alt_sites, args.n, replace=False):
        p, s = int(sites.pos.values[i]), sites.strand.values[i]
        d = int(rng.integers(3, 51)) * (1 if rng.random() < 0.5 else -1)
        var.append((i, p, p + d, None, "random_snv"))
    # windows centred on the target position (features are read at the window centre)
    refw, altw, meta = [], [], []
    for (i, tpos, vpos, b, kind) in var:
        c, s = sites.chrom.values[i], sites.strand.values[i]
        w = g.windows([c], [tpos], [s])[0]
        k = vpos - tpos + WIN if s == "+" else tpos - vpos + WIN
        if b is None:
            b = int((w[k] + rng.integers(1, 4)) % 4) if w[k] < 4 else 0
        if w[k] == b or w[k] == 4:
            continue
        wa = w.copy(); wa[k] = b
        refw.append(w); altw.append(wa); meta.append((int(i), int(tpos), int(vpos), kind, int(w[k]), int(b)))
    Fr, Fa = [], []
    with torch.no_grad():
        for s0 in range(0, len(refw), 32):
            Fr.append(trunk(torch.as_tensor(np.stack(refw[s0:s0 + 32]), device=dev)).float().cpu().numpy())
            Fa.append(trunk(torch.as_tensor(np.stack(altw[s0:s0 + 32]), device=dev)).float().cpu().numpy())
    Fr, Fa = np.concatenate(Fr), np.concatenate(Fa)
    print("variants", len(meta), flush=True)
    A = np.zeros((20, len(meta), n)); shift = np.zeros((20, len(meta)))
    for si, seed in enumerate(range(1, 21)):
        m = al.load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", F.shape[1], X.shape[1], len(ct), n_sys, sys_idx, dev)
        with torch.no_grad():
            hr = m.site(torch.as_tensor(Fr, device=dev)).cpu().numpy().astype(np.float64)
            ha = m.site(torch.as_tensor(Fa, device=dev)).cpu().numpy().astype(np.float64)
        dH = np.concatenate([ha - hr, np.zeros((len(hr), 1))], 1)
        M = al.ig_matrices(m, X, base, dev, steps=64); Mn = (M[neuron] - M[tr].mean(0, keepdims=True)).mean(0)  # [33, 712]
        A[si] = al.rbp_level(dH @ Mn, n)
        G = al.g_values(m, X, dev); Dd = dH @ G.T; Ddc = Dd - Dd[:, tr].mean(1, keepdims=True); shift[si] = Ddc[:, neuron].mean(1)
    absrank = lambda v, j: (np.abs(v) > np.abs(v[..., j:j + 1])).sum(-1) + 1  # noqa: E731
    Ae = A.mean(0)
    ens_best = np.minimum(absrank(Ae, i1), absrank(Ae, i2))
    seed_best = np.minimum(absrank(A, i1), absrank(A, i2))  # [20, V]
    seeds_top10 = (seed_best <= 10).sum(0); nova1_neg = (A[:, :, i1] < 0).sum(0)
    from scipy.stats import spearmanr
    halfsp = np.array([spearmanr(A[:10, v].mean(0), A[10:, v].mean(0))[0] for v in range(len(meta))])
    kinds = np.array([m_[3] for m_ in meta])
    res = {"neuron_scale": scale, "n_variants": len(meta), "by_set": {}}
    for k in sorted(set(kinds)):
        sel = kinds == k
        res["by_set"][k] = {
            "n": int(sel.sum()),
            "fraction_ensemble_best_abs_rank_le_4": float((ens_best[sel] <= 4).mean()),
            "fraction_ensemble_NOVA1_abs_rank_1": float((absrank(Ae, i1)[sel] == 1).mean()),
            "fraction_seeds_top10_ge_14": float((seeds_top10[sel] >= 14).mean()),
            "median_seeds_top10": float(np.median(seeds_top10[sel])),
            "fraction_NOVA1_negative_ge_19_of_20": float((nova1_neg[sel] >= 19).mean()),
            "fraction_NOVA1_same_sign_ge_19_of_20": float(((nova1_neg[sel] >= 19) | (nova1_neg[sel] <= 1)).mean()),
            "median_half_ensemble_spearman": float(np.median(halfsp[sel])),
            "fraction_half_ensemble_spearman_ge_0.31": float((halfsp[sel] >= 0.31).mean()),
            "median_abs_neuron_shift": float(np.median(np.abs(shift.mean(0)[sel]))),
            "ensemble_top_abs_rbp_counts": {r: int(c) for r, c in zip(*np.unique([rbp[int(np.argmax(np.abs(Ae[v])))] for v in np.nonzero(sel)[0]], return_counts=True)) if c >= 5}}
    res["MAP2_reference"] = {"ensemble_NOVA1_abs_rank": 1, "ensemble_NOVA2_abs_rank": 4, "seeds_either_top10_by_abs": 14, "NOVA1_negative_seeds": 19, "half_ensemble_spearman": 0.313}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "map2_nova_null.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "map2_nova_null_attr.npz", A=A.astype(np.float32), shift=shift, meta=np.array(meta, dtype=object), rbp=np.array(rbp))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
