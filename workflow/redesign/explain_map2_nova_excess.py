#!/usr/bin/env python3
"""MAP2-specific part of the attribution: MAP2's neuron attribution of the variant shift minus the mean over the 400
null variants of the same class (random fold-0 held-out donors, intron +1 G>T, target one nucleotide upstream), in
units of the null standard deviation, per RBP; ensemble of fold-0 seeds 1-20. Also the same for random SNVs.
Usage: python explain_map2_nova_excess.py --gpu 1  (after explain_map2_nova_null.py)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
import attrib_lib as al  # noqa: E402

OUT = R2 / "explain/nova_family"
CHROM, VPOS, CRYPTIC = "chr2", 209696351, 209696349


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values; tr = np.nonzero(train)[0]; neuron = np.nonzero((ct.system.values == "neuron") & train)[0]
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, ["chr2", "chr13", "chr20"])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    w = g.windows([CHROM], [CRYPTIC], ["+"])[0]; wa = w.copy(); wa[VPOS - CRYPTIC + WIN] = 3
    with torch.no_grad():
        f2 = trunk(torch.as_tensor(np.stack([w, wa]), device=dev)).float()
    z = np.load(OUT / "map2_nova_null_attr.npz", allow_pickle=True); A0, meta, rbp = z["A"], z["meta"], list(z["rbp"]); n = len(rbp)
    base = X[train].mean(0); Am = np.zeros((20, n))
    for si, seed in enumerate(range(1, 21)):
        m = al.load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", F.shape[1], X.shape[1], len(ct), n_sys, sys_idx, dev)
        with torch.no_grad():
            h = m.site(f2).cpu().numpy().astype(np.float64)
        dH = np.concatenate([h[1] - h[0], [0.0]])
        M = al.ig_matrices(m, X, base, dev, steps=64); Mn = (M[neuron] - M[tr].mean(0, keepdims=True)).mean(0)
        Am[si] = al.rbp_level(dH @ Mn, n)
    i1, i2 = rbp.index("NOVA1"), rbp.index("NOVA2"); kinds = np.array([m_[3] for m_ in meta])
    res = {"MAP2_ensemble_NOVA1": float(Am.mean(0)[i1]), "MAP2_ensemble_NOVA2": float(Am.mean(0)[i2])}
    for k in ("donor_plus1_at_upstream1", "random_snv"):
        E = A0[:, kinds == k].mean(0)  # ensemble attribution per null variant [V, n]
        mu0, sd0 = E.mean(0), E.std(0) + 1e-12
        exc = (Am.mean(0) - mu0) / sd0
        pct = lambda j: float((E[:, j] <= Am.mean(0)[j]).mean())  # noqa: E731
        o = np.argsort(-np.abs(exc))
        res[k] = {"NOVA1_null_mean": float(mu0[i1]), "NOVA1_null_sd": float(sd0[i1]), "NOVA1_MAP2_percentile_in_null": pct(i1),
                  "NOVA2_MAP2_percentile_in_null": pct(i2),
                  "NOVA1_excess_z": float(exc[i1]), "NOVA2_excess_z": float(exc[i2]),
                  "NOVA1_rank_by_abs_excess": int(np.nonzero(o == i1)[0][0]) + 1, "NOVA2_rank_by_abs_excess": int(np.nonzero(o == i2)[0][0]) + 1,
                  "top10_abs_excess": [(rbp[j], round(float(exc[j]), 2)) for j in o[:10]],
                  "max_abs_excess_z": float(np.abs(exc).max())}
        # how unusual is the largest excess? the same statistic for each null variant against the others
        mx = np.abs((E - mu0) / sd0).max(1); res[k]["null_max_abs_excess_median"] = float(np.median(mx)); res[k]["MAP2_max_excess_percentile"] = float((mx <= np.abs(exc).max()).mean())
    (OUT / "map2_nova_excess.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
