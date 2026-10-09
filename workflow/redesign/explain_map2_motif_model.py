#!/usr/bin/env python3
"""MAP2 with the motif-grounded model: each RBP acts on a site only through its own motif densities, so its
contribution z_k(c) * g_k(s) is exact. Fold-0 motif models (seeds 1-3, tag v2; chr2 never in training) and the
motif-permuted control. For the MAP2 canonical donor (chr2:209,696,350, reference sequence): NOVA1 and NOVA2
contributions averaged over neuron training cell types (centred over covered training cell types), and their
percentile among all fold-0 held-out alternative donors; NOVA motif densities at the MAP2 donor versus other donors.
Usage: python explain_map2_motif_model.py --gpu 1
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, MotifDeviation, R2, MIN_MEAN, EPS, FOLDS  # noqa: E402

OUT = R2 / "explain/nova_family"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values; neuron = (ct.system.values == "neuron") & train
    chrom, split = sites.chrom.values, sites.split.values
    fit = (split == "train") & ~np.isin(chrom, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6; Fs = ((F - mu) / sd).astype(np.float32)
    Mp = np.load(R2 / "embed/motif_profiles.npy").astype(np.float32); mrbps = [l.strip() for l in open(R2 / "embed/motif_rbps.txt") if l.strip()]
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"])
    Zm = e["z"][:len(ct)][:, [names.index(r) for r in mrbps]]
    covm = (N >= MIN_MEAN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    ev = (split == "train") & np.isin(chrom, FOLDS[0]) & (covm.sum(1) >= 2) & (pooled >= EPS) & (pooled <= 1 - EPS) & (sites.type.values == "donor")
    i_map2 = int(np.nonzero((sites.gene.values == "ENSG00000078018") & (sites.pos.values == 209696350) & (sites.type.values == "donor"))[0][0])
    idx = np.union1d(np.nonzero(ev)[0], [i_map2]); pos_map2 = int(np.nonzero(idx == i_map2)[0][0])
    k1, k2 = mrbps.index("NOVA1"), mrbps.index("NOVA2")
    res = {"MAP2_in_evaluation_set": bool(ev[i_map2]), "n_donors": int(len(idx)),
           "MAP2_motif_density_NOVA1_by_region": Mp[i_map2, k1].tolist(), "MAP2_motif_density_NOVA2_by_region": Mp[i_map2, k2].tolist(),
           "NOVA1_density_percentile_by_region": [float((Mp[idx, k1, r] <= Mp[i_map2, k1, r]).mean()) for r in range(5)],
           "NOVA2_density_percentile_by_region": [float((Mp[idx, k2, r] <= Mp[i_map2, k2, r]).mean()) for r in range(5)]}
    perm = None
    prng = np.random.default_rng(0)
    while True:
        p_ = prng.permutation(len(mrbps))
        if (p_ != np.arange(len(mrbps))).all():
            perm = p_; break
    for design in ("motif", "motif_perm"):
        Mq = Mp[:, perm] if design == "motif_perm" else Mp
        f = np.concatenate([Fs[idx], Mq[idx].reshape(len(idx), -1)], 1)
        per = []
        for seed in (1, 2, 3):
            m = MotifDeviation(F.shape[1], X.shape[1], Zm, 5, 32, 256, 0.2).to(dev)
            m.load_state_dict(torch.load(R2 / f"runs/{design}_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
            with torch.no_grad():
                g = np.concatenate([m.contributions(torch.as_tensor(f[s:s + 4096], device=dev)).cpu().numpy() for s in range(0, len(f), 4096)])
            cov = covm[idx]
            out = {}
            for nm, k in (("NOVA1", k1), ("NOVA2", k2)):
                C = g[:, k:k + 1] * Zm[None, :, k]  # [sites, cell types]
                Cc = C - np.nanmean(np.where(cov, C, np.nan), 1, keepdims=True)
                v = Cc[:, neuron].mean(1)
                out[nm] = {"MAP2_neuron_contribution": float(v[pos_map2]), "percentile_among_donors": float((v <= v[pos_map2]).mean()),
                           "abs_percentile_among_donors": float((np.abs(v) <= abs(v[pos_map2])).mean())}
                # rank of this RBP among all 127 at MAP2 by absolute neuron contribution
            allC = g[pos_map2][None, :] * Zm  # [cell types, 127]
            allCc = allC - np.nanmean(np.where(cov[pos_map2][:, None], allC, np.nan), 0, keepdims=True)
            vv = allCc[neuron].mean(0); o = np.argsort(-np.abs(vv))
            out["MAP2_rank_NOVA1_of_127_abs"] = int(np.nonzero(o == k1)[0][0]) + 1; out["MAP2_rank_NOVA2_of_127_abs"] = int(np.nonzero(o == k2)[0][0]) + 1
            out["MAP2_top5"] = [(mrbps[j], round(float(vv[j]), 4)) for j in o[:5]]
            per.append(out)
        res[design] = per
    (OUT / "map2_motif_model.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
