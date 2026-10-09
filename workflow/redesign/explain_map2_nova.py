#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T: does gradient attribution name NOVA1 or NOVA2 (either counts), reproducibly?

Models: fold-0 FiLM deviation parts, seeds 1-20 (tag v2; chr2 never in training).
Targets, in neuron cell types (centred over training cell types):
  cryptic_alt   deviation of the cryptic donor (209,696,349) on the alternative sequence
  variant_shift change of that deviation caused by the variant (alternative minus reference sequence)
Methods: integrated gradients from the mean training condition (closed form, attrib_lib), and the manuscript's
gradient x standardized input at the neuron condition. Per RBP the system and cell-type entries are summed.
Reported per model: ranks (1 = most positive contribution, and by absolute value) of NOVA1, NOVA2 and of their sum
among 356 RBPs (the sum is ranked against all RBPs' single values and against all 63,190 pairwise sums of RBPs).
Usage: python explain_map2_nova.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
import attrib_lib as al  # noqa: E402

CHROM, VPOS, ALT, CRYPTIC = "chr2", 209696351, "T", 209696349
OUT = R2 / "explain/nova_family"


def ranks(v, i):
    return int((v > v[i]).sum()) + 1, int((np.abs(v) > abs(v[i])).sum()) + 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, ["chr2", "chr13", "chr20"])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    w = g.windows([CHROM], [CRYPTIC], ["+"])[0].copy(); wa = w.copy(); wa[VPOS - CRYPTIC + WIN] = "ACGT".index(ALT)
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([w, wa]), device=dev)).float().cpu().numpy()  # standardized [2, 384]
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); n = len(rbp)
    i1, i2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    neuron = np.nonzero((ct.system.values == "neuron") & train)[0]
    base = X[train].mean(0); tr = np.nonzero(train)[0]
    out = {"neuron_training_cell_types": len(neuron), "per_seed": []}
    allA = {}
    for seed in range(1, 21):
        m = al.load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", F.shape[1], X.shape[1], len(ct), n_sys, sys_idx, dev)
        with torch.no_grad():
            h = m.site(torch.as_tensor(feats, device=dev)).cpu().numpy().astype(np.float64)
        H = np.concatenate([h, np.ones((2, 1))], 1)  # rows: reference, alternative
        M = al.ig_matrices(m, X, base, dev, steps=64); Mc = M - M[tr].mean(0, keepdims=True)
        J = al.local_jacobian(m, X, dev)
        Jc = J  # gradient of D(i,c) w.r.t. x_c; centring removes 1/n of it, negligible for ranking
        G = al.g_values(m, X, dev); D = H @ G.T; Dc = D - D[:, tr].mean(1, keepdims=True)
        res = {"seed": seed, "cryptic_alt_neuron_dev": float(Dc[1, neuron].mean()), "variant_shift_neuron": float((Dc[1] - Dc[0])[neuron].mean())}
        for tgt, vec in (("cryptic_alt", H[1]), ("variant_shift", H[1] - H[0])):
            ig = al.rbp_level(np.einsum("k,ckr->cr", vec, Mc[neuron]).mean(0), n)
            gxi = al.rbp_level((np.einsum("k,ckr->cr", vec, Jc[neuron]) * X[neuron]).mean(0), n)
            for meth, v in (("ig", ig), ("grad_x_input", gxi)):
                allA.setdefault((tgt, meth), []).append(v)
                s = v[i1] + v[i2]; pair = (v[:, None] + v[None, :])[np.triu_indices(n, 1)]
                res[f"{tgt}/{meth}"] = {"NOVA1": v[i1], "NOVA2": v[i2], "rank_NOVA1": ranks(v, i1), "rank_NOVA2": ranks(v, i2),
                                        "best_rank_either": min(ranks(v, i1)[0], ranks(v, i2)[0]),
                                        "sum_rank_among_pairs": int((pair > s).sum()) + 1, "n_pairs": len(pair),
                                        "top5": [rbp[j] for j in np.argsort(-v)[:5]]}
        out["per_seed"].append(res)
    summ = {}
    for (tgt, meth), A in allA.items():
        A = np.array(A); h1, h2 = A[:10].mean(0), A[10:].mean(0); full = A.mean(0)
        from scipy.stats import spearmanr
        br = [min(int((a > a[i1]).sum()) + 1, int((a > a[i2]).sum()) + 1) for a in A]
        summ[f"{tgt}/{meth}"] = {
            "half_ensemble_spearman": float(spearmanr(h1, h2)[0]),
            "ensemble_rank_NOVA1": ranks(full, i1), "ensemble_rank_NOVA2": ranks(full, i2),
            "ensemble_sign_NOVA1": float(np.sign(full[i1])), "ensemble_sign_NOVA2": float(np.sign(full[i2])),
            "seeds_NOVA1_positive": int((A[:, i1] > 0).sum()), "seeds_NOVA2_positive": int((A[:, i2] > 0).sum()),
            "seeds_either_in_top10": int(sum(b <= 10 for b in br)), "seeds_either_in_top20": int(sum(b <= 20 for b in br)),
            "chance_either_in_top10": 1 - (346 / 356) * (345 / 355),
            "median_best_rank_either": float(np.median(br)),
            "ensemble_top10": [rbp[j] for j in np.argsort(-full)[:10]]}
    out["summary"] = summ
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "map2_nova_family.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))
    print("cryptic deviation in neurons per seed:", [round(r["cryptic_alt_neuron_dev"], 3) for r in out["per_seed"]])
    print("variant shift in neurons per seed:", [round(r["variant_shift_neuron"], 3) for r in out["per_seed"]])


if __name__ == "__main__":
    main()
