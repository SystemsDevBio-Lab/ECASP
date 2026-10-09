#!/usr/bin/env python3
"""Verification part b: (1) where NOVA1 ranks under several definitions of 'neuron z'; (2) why NOVA1 is the top-magnitude
RBP: input size vs gradient size, and the site-independent offset (beta) term vs the site-dependent (gamma) term of the
FiLM deviation at random fold-0 held-out alternative donors; (3) unit-matched |value| percentile of the MAP2 cryptic
gain against the pair-difference null (null_per_model.npz of explain_map2_model_null.py).
Output: R2/explain/verify/verify_map2_model_b.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN, EPS  # noqa: E402

OUT = R2 / "explain/verify"
STEPS = 64


def rank_desc(v, j):
    return int((v > v[j]).sum()) + 1


def main():
    dev = "cuda:1"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values; isneu = ct.system.values == "neuron"
    neu = np.nonzero(isneu)[0]; trn = np.nonzero(train)[0]
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    rbp = [str(x) for x in e["rbp_names"]]; conds = [str(x) for x in e["conditions"]]; NR = len(rbp); iN1 = rbp.index("NOVA1")
    z = e["z"].astype(np.float64)
    zsn = z[conds.index("system:neuron")]
    zct_neu = z[:145][neu].mean(0)
    base = X_cond[train].mean(0).astype(np.float64)
    xin_ct = (X_cond[neu].mean(0) - base)  # IG input at neuron cell types (mean), both blocks
    res = {"NOVA1_rank_abs": {"system_neuron_z": rank_desc(np.abs(zsn), iN1), "neuron_celltype_z_mean": rank_desc(np.abs(zct_neu), iN1),
                              "ig_input_ct_sum_blocks": rank_desc(np.abs(xin_ct[:NR] + xin_ct[NR:]), iN1),
                              "ig_input_ct_system_block": rank_desc(np.abs(xin_ct[:NR]), iN1)},
           "NOVA1_values": {"system_neuron_z": float(zsn[iN1]), "neuron_celltype_z_mean": float(zct_neu[iN1])},
           "top5_neuron_celltype_z_mean": [(rbp[j], float(zct_neu[j])) for j in np.argsort(-np.abs(zct_neu))[:5]]}
    # gradient size and beta vs gamma at random null donors
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    cand = np.nonzero((sites.split.values == "train") & np.isin(sites.chrom.values, FOLDS[0]) & (sites.type.values == "donor")
                      & (pooled >= EPS) & (pooled <= 1 - EPS) & (covm.sum(1) >= 2) & (sites.gene.values != "ENSG00000078018"))[0]
    idx = np.sort(np.random.default_rng(99).choice(cand, 1000, replace=False))
    fit0 = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu0, sd0 = F[fit0].mean(0), F[fit0].std(0) + 1e-6
    Fs = torch.as_tensor(((F[idx] - mu0) / sd0).astype(np.float32), device=dev)
    X145 = torch.as_tensor(X_cond, device=dev); bt = torch.as_tensor(base, device=dev, dtype=torch.float32)[None]
    ens_b = np.zeros(NR); ens_g = np.zeros((1000, NR)); gbar_beta = np.zeros(2 * NR); gbar_gam = np.zeros((1000, 2 * NR))
    for seed in range(1, 21):
        model = Deviation("film", 384, 712, len(ct), n_sys, sys_idx).to(dev)
        model.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); model.eval()
        w = model.w.weight[0].detach().double()
        with torch.no_grad():
            h = model.site(Fs).double()
        Jb = torch.zeros(145, 64, 712, device=dev, dtype=torch.float64)
        for a in (np.arange(STEPS) + 0.5) / STEPS:
            J = torch.autograd.functional.jacobian(lambda x: model.cond(x).sum(0), bt + float(a) * (X145 - bt), vectorize=True)
            Jb += J.permute(1, 0, 2).double() / STEPS
        dX = (X145 - bt).double()
        Jg = Jb[:, :32] * w[None, :, None]; Jbeta = (Jb[:, 32:] * w[None, :, None]).sum(1)  # [145, 32, 712], [145, 712]
        Qb = (Jbeta * dX)[neu].mean(0) - (Jbeta * dX)[trn].mean(0)
        Qg = (Jg * dX[:, None])[neu].mean(0) - (Jg * dX[:, None])[trn].mean(0)
        Ab = Qb.cpu().numpy(); Ag = (h @ Qg).cpu().numpy()
        ens_b += (Ab[:NR] + Ab[NR:]) / 20; ens_g += (Ag[:, :NR] + Ag[:, NR:]) / 20
        # path-mean gradient at the neuron cell types (no input factor)
        gbar_beta += Jbeta[neu].mean(0).cpu().numpy() / 20
        gbar_gam += (h @ Jg[neu].mean(0)).cpu().numpy() / 20
    tot = ens_g + ens_b[None]
    vb = ens_b.sum(); vg = ens_g.sum(1); vt = tot.sum(1)
    gr = gbar_gam + gbar_beta[None]; gr_r = np.abs(gr[:, :NR]) + np.abs(gr[:, NR:])
    res["null_decomposition"] = {
        "beta_term_total_neuron_value": float(vb), "gamma_term_value_median": float(np.median(vg)),
        "gamma_term_value_p10_p90": [float(np.percentile(vg, 10)), float(np.percentile(vg, 90))],
        "total_value_median": float(np.median(vt)), "frac_sites_total_positive": float((vt > 0).mean()),
        "frac_sites_gamma_positive": float((vg > 0).mean()),
        "NOVA1_rank_abs_beta_term": rank_desc(np.abs(ens_b), iN1), "beta_term_top5": [(rbp[j], float(ens_b[j])) for j in np.argsort(-np.abs(ens_b))[:5]],
        "frac_sites_NOVA1_rank1_abs_gamma_only": float(np.mean([rank_desc(np.abs(ens_g[i]), iN1) == 1 for i in range(1000)])),
        "frac_sites_NOVA1_rank1_abs_total": float(np.mean([rank_desc(np.abs(tot[i]), iN1) == 1 for i in range(1000)])),
        "frac_sites_NOVA1_rank1_abs_gradient_only_sum_blocks": float(np.mean([rank_desc(gr_r[i], iN1) == 1 for i in range(1000)])),
        "NOVA1_rank_abs_gradient_beta_only_sum_blocks": rank_desc(np.abs(gbar_beta[:NR]) + np.abs(gbar_beta[NR:]), iN1),
    }
    # (3) unit-matched |value| percentile for the MAP2 cryptic gain
    d = np.load(R2 / "explain/map2_model/null_per_model.npz", allow_pickle=True)
    pm = np.load(R2 / "explain/map2_model/per_model.npz", allow_pickle=True)
    tg = [str(t) for t in d["map2_targets"]]
    pair_val = np.abs(d["ig_ct_pair_rbp"].astype(np.float64).mean(0).sum(-1))
    site_val = np.abs(d["ig_ct_rbp"].astype(np.float64).mean(0).sum(-1))
    mv = d["map2_ig_ct_rbp"].mean(0).sum(-1)
    f0 = np.nonzero(pm["folds"] == 0)[0]
    H, A, G = pm["H"][f0], pm["A"][f0], pm["G"][f0]
    tr160 = np.concatenate([train, np.zeros(15, bool)])
    sp = []
    for mi in range(20):
        Dp = H[mi] @ G[mi].T; mc = Dp[:, tr160].mean(1); s_ = 1 / (1 + np.exp(-(A[mi][:, None] + Dp - mc[:, None])))
        sp.append((s_ * (1 - s_))[:, tr160].mean(1))
    sp = np.mean(sp, 0)  # [4] can_ref, can_alt, cry_ref, cry_alt
    gain_logit_equiv = abs(mv[tg.index("gain_cry_lin")]) / sp[2:].mean()
    res["unit_check"] = {"sigmoid_prime_mean_can_ref_can_alt_cry_ref_cry_alt": sp.tolist(),
                         "map2_values": {t: float(v) for t, v in zip(tg, mv)},
                         "gain_cry_abs_pct_vs_pairs_as_reported": float((pair_val < abs(mv[tg.index("gain_cry_lin")])).mean()),
                         "gain_cry_abs_pct_vs_pairs_logit_equivalent": float((pair_val < gain_logit_equiv).mean()),
                         "dchg_cry_abs_pct_vs_pairs": float((pair_val < abs(mv[tg.index("dchg_cry")])).mean()),
                         "loss_can_abs_pct_vs_pairs_as_reported": float((pair_val < abs(mv[tg.index("loss_can_lin")])).mean()),
                         "loss_can_abs_pct_vs_pairs_logit_equivalent": float((pair_val < abs(mv[tg.index("loss_can_lin")]) / sp[:2].mean()).mean()),
                         "dev_cry_alt_abs_pct_vs_sites": float((site_val < abs(mv[tg.index("dev_cry_alt")])).mean())}
    print(json.dumps(res, indent=1))
    (OUT / "verify_map2_model_b.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
