#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T, part 2: is any RBP attribution reproducible, and is the variant neuron-dependent through
MAP2 expression?

Models: 20 fold-0 FiLM deviation parts (seeds 1-20, tag v2; chr2 never in training) and the fold-0 average part.
Attribution for the cryptic donor's deviation in neuron cell types: integrated gradients over the condition vector
(16 steps from the mean training-cell-type condition), summed per RBP over the system and cell-type-minus-system
parts. Stability: RBP attributions averaged within seeds 1-10 and within seeds 11-20, Spearman correlation of the two
averages. Module: RBPs whose expression correlates >= 0.8 with NOVA1 across training cell types.
Burden: per system, MAP2 short-read expression (CPM) x predicted increase of cryptic-donor usage.
Usage: python case_map2_ensemble.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

CHROM, VPOS, ALT, DONOR, CRYPTIC = "chr2", 209696351, "T", 209696350, 209696349


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.manual_seed(0)
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    train_ct = ~ct.held_out.values
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([win(CRYPTIC, False), win(CRYPTIC, True)]), device=dev)).float()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    neuron = np.nonzero(ct.system.values == "neuron")[0]
    X = torch.as_tensor(X_cond_np, device=dev); base = X[torch.as_tensor(train_ct, device=dev)].mean(0, keepdim=True)
    attrs, usage = [], []
    for seed in range(1, 21):
        head = Deviation("film", 384, X_cond_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
        head.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); head.eval()
        with torch.no_grad():
            D = head(feats, X); Dc = D - D[:, torch.as_tensor(train_ct, device=dev)].mean(1, keepdim=True)
            usage.append(torch.sigmoid(avg(feats)[:, 0:1] + Dc).cpu().numpy())
        ig = torch.zeros_like(X)
        for a in np.linspace(1 / 16, 1, 16):
            Xi = (base + a * (X - base)).detach().requires_grad_(True)
            Di = head(feats[1:2], Xi)
            Di = Di - Di[:, torch.as_tensor(train_ct, device=dev)].mean(1, keepdim=True)
            Di[0, torch.as_tensor(neuron, device=dev)].sum().backward()
            ig += Xi.grad / 16
        contrib = ((X - base) * ig).detach().cpu().numpy()[neuron]
        attrs.append((contrib[:, :nr] + contrib[:, nr:]).mean(0))
    A = np.array(attrs)
    h1, h2 = A[:10].mean(0), A[10:].mean(0)
    rank = lambda v, k: int(np.nonzero(np.argsort(-v) == rbp.index(k))[0][0]) + 1  # noqa: E731
    lc = e["log_cpm"][:len(ct)][train_ct]
    nova = lc[:, rbp.index("NOVA1")]
    module = [r for k, r in enumerate(rbp) if np.corrcoef(lc[:, k], nova)[0, 1] >= 0.8]
    mod_idx = [rbp.index(r) for r in module]
    per_seed_mod = A[:, mod_idx].sum(1)
    U = np.mean(usage, 0)
    gexp = np.load(R2 / "condition/gene_expression.npz", allow_pickle=True)
    gi = list(gexp["genes"]).index("ENSG00000078018"); cpm = np.expm1(gexp["log_cpm"][:, gi]); conds = list(gexp["conditions"])
    sysn = ct.system.values
    burden = {}
    for s in sorted(set(sysn)):
        gain = float((U[1] - U[0])[sysn == s].mean()); c = float(cpm[conds.index(f"system:{s}")])
        burden[s] = {"cryptic_gain": gain, "MAP2_cpm": c, "expression_weighted_gain": gain * c}
    res = {
        "half_ensemble_spearman_of_rbp_attributions": float(spearmanr(h1, h2)[0]),
        "nova1_rank_full_ensemble": rank(A.mean(0), "NOVA1"), "nova1_rank_half1": rank(h1, "NOVA1"), "nova1_rank_half2": rank(h2, "NOVA1"),
        "nova1_rank_per_seed": [rank(a, "NOVA1") for a in A],
        "top10_full_ensemble": [rbp[i] for i in np.argsort(-A.mean(0))[:10]],
        "nova1_module": module, "module_attribution_mean": float(per_seed_mod.mean()),
        "module_attribution_positive_seeds": int((per_seed_mod > 0).sum()),
        "burden_by_system": burden}
    (R2 / "case_map2_ensemble.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "burden_by_system"}, indent=1))
    for s, v in sorted(burden.items(), key=lambda kv: -kv[1]["expression_weighted_gain"]):
        print(f"   {s:20s} gain {v['cryptic_gain']:+.4f}  MAP2 CPM {v['MAP2_cpm']:8.1f}  expression-weighted {v['expression_weighted_gain']:8.2f}")


if __name__ == "__main__":
    main()
