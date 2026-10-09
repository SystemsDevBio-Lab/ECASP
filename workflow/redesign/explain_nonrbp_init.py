#!/usr/bin/env python3
"""How much of a gene's attribution is set by the random initialization of the condition network?

The fold-0 models stop after 1-2 epochs (best validation epoch), and runs with the same seed share the initial weights
and the batch order whatever the condition panel (round2_train.py seeds torch before building the model; the condition
network's input width is 712 for every panel). So input position j of two panels starts from the same random weights.
1. Weight change: relative Frobenius distance between trained and initial weights, per layer (initial weights rebuilt
   with torch.manual_seed(seed) exactly as round2_train.py does).
2. Position-aligned agreement of attributions between panels (gene j of panel A against gene j of panel B; unrelated
   genes except for the twin panel): Spearman of per-seed attribution vectors for the same seed versus different seeds
   (MAP2 attributions from explain_nonrbp_map2.py, neuron attributions from explain_nonrbp_attrib.py).
3. MAP2 attribution with the condition network reset to its initial weights (trained site network and output weights
   kept): Spearman over genes with the trained model's attribution, per seed, against a different seed's initial weights.
Output: round2/explain/nonrbp_control/init.json. Usage: python explain_nonrbp_init.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, FOLDS, R2  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
from attrib_lib import load_film, ig_matrices, rbp_level  # noqa: E402
from explain_nonrbp_attrib import cond_matrix, PANELS  # noqa: E402

OUT = R2 / "explain/nonrbp_control"
CHROM, VPOS, ALT, CRYPTIC = "chr2", 209696351, "T", 209696349


def init_state(seed, d_cond, n_ct, n_sys, sys_idx):
    torch.manual_seed(seed)
    return Deviation("film", 384, d_cond, n_ct, n_sys, sys_idx).state_dict()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seeds", type=int, default=20); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_rbp, sys_idx, n_sys = load()
    n = len(ct); train = ~ct.held_out.values.astype(bool); neuron = np.nonzero(ct.system.values == "neuron")[0]
    res = {"weight_change": {}, "aligned_agreement": {}, "map2_init_condition_net": {}}
    # 1. weight change
    for p in ["rbp", "matched1", "topvar", "random", "twin"]:
        rel = {}
        for seed in range(1, args.seeds + 1):
            st = torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", map_location="cpu")
            s0 = init_state(seed, X_rbp.shape[1], n, n_sys, sys_idx)
            for k in st:
                if k.endswith("weight"):
                    rel.setdefault(k, []).append(float((st[k].float() - s0[k].float()).norm() / s0[k].float().norm()))
        res["weight_change"][p] = {k: float(np.mean(v)) for k, v in rel.items()}
        print(p, "relative weight change:", {k: round(float(np.mean(v)), 3) for k, v in rel.items()})
    # 2. aligned agreement
    for fname, kinds in (("map2_per_seed.npz", ["ig_cryptic_deviation", "ig_variant_effect", "grad_x_input_variant_effect"]),
                         ("attrib_neuron_per_seed.npz", ["abs", "signed"])):
        z = np.load(OUT / fname)
        for kind in kinds:
            tab = {}
            for a in ["rbp"]:
                for b in ["rbp", "matched1", "matched2", "matched3", "topvar", "random", "twin"]:
                    A, B = z[f"{a}|{kind}"], z[f"{b}|{kind}"]; S = min(len(A), len(B))
                    same = [spearmanr(A[s], B[s])[0] for s in range(S)] if a != b else []
                    diff = [spearmanr(A[s], B[(s + 1) % S])[0] for s in range(S)]
                    tab[b] = dict(same_seed=float(np.mean(same)) if same else None, different_seed=float(np.mean(diff)))
            res["aligned_agreement"][f"{fname.split('_per')[0]}|{kind}"] = tab
            print(f"{fname.split('_per')[0]:14s} {kind:28s}", {b: (None if v['same_seed'] is None else round(v['same_seed'], 3), round(v['different_seed'], 3)) for b, v in tab.items()})
    # 3. MAP2 attribution with the condition network at its initial weights
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    w = g.windows([CHROM], [CRYPTIC], ["+"])[0].copy(); w[VPOS - CRYPTIC + WIN] = "ACGT".index(ALT)
    with torch.no_grad():
        feat = trunk(torch.as_tensor(w[None], device=dev)).float()
    for p in ["rbp", "matched1", "topvar", "twin"]:
        X, e = cond_matrix(R2 / "condition" / PANELS[p], ct); ng = len(e["rbp_names"]); base = X[train].mean(0)
        trained, initc = [], []
        for seed in range(1, args.seeds + 1):
            m = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", F.shape[1], X.shape[1], n, n_sys, sys_idx, dev)
            with torch.no_grad():
                h = m.site(feat); H = torch.cat([h, torch.ones_like(h[:, :1])], 1).double().cpu().numpy()[0]
            M = ig_matrices(m, X, base, dev, steps=32); trained.append(rbp_level(H @ (M[neuron].mean(0) - M[train].mean(0)), ng))
            s0 = init_state(seed, X.shape[1], n, n_sys, sys_idx)
            m.cond.load_state_dict({k[5:]: v for k, v in s0.items() if k.startswith("cond.")})
            M = ig_matrices(m, X, base, dev, steps=32); initc.append(rbp_level(H @ (M[neuron].mean(0) - M[train].mean(0)), ng))
        S = len(trained)
        same = [spearmanr(trained[s], initc[s])[0] for s in range(S)]
        diff = [spearmanr(trained[s], initc[(s + 1) % S])[0] for s in range(S)]
        res["map2_init_condition_net"][p] = dict(trained_vs_own_init=float(np.mean(same)), trained_vs_other_seed_init=float(np.mean(diff)),
                                                 per_seed_own=[round(float(x), 3) for x in same])
        print(f"MAP2 cryptic-donor IG, {p}: trained vs its own initial condition net {np.mean(same):+.3f}, vs another seed's {np.mean(diff):+.3f}")
    (OUT / "init.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
