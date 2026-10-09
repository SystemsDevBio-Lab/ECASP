#!/usr/bin/env python3
"""Positive controls, part 4: the MAP2 variant (chr2:209,696,351 G>T) measured against the base rates of part 2.

For the cryptic donor (209,696,349) and the canonical donor (209,696,350), reference and alternative windows, the 20
fold-0 seeds (chr2 never fitted) give site vectors; integrated gradients from the mean training condition (64 steps,
closed form via attrib_lib) are centred on all training cell types (the variant site has no coverage of its own) and
averaged over (a) all neuron cell types (the choice of case_map2_ensemble.py) and (b) the training cell types of the
neuron and sensory neuron systems. Reported per allele and for the alternative-minus-reference difference: NOVA1 rank by
|attribution| and by signed value (descending, as case_map2_ensemble.py ranked), sign, per-seed ranks, half-ensemble
Spearman, top 10 RBPs, the predicted centred deviation in the group, and the same quantities for local gradient x
input; and the base rate from sets.json (how often NOVA1 is top 10 for native neuron-covered sites).
Output: round2/explain/known/map2_vs_baserate.json
Usage: python explain_known_map2.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2, load  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
import attrib_lib as al  # noqa: E402

CHROM, VPOS, ALT, DONOR, CRYPTIC = "chr2", 209696351, "T", 209696350, 209696349
OUT = R2 / "explain/known"


def ranks_abs(v):
    return np.argsort(np.argsort(-np.abs(v))) + 1


def ranks_signed(v):
    return np.argsort(np.argsort(-v)) + 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values.astype(bool); C = len(ct)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"]); nr = len(names)
    k_nova = names.index("NOVA1")
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()

    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    labels = ["cryptic_ref", "cryptic_alt", "canonical_ref", "canonical_alt"]
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([win(CRYPTIC, False), win(CRYPTIC, True), win(DONOR, False), win(DONOR, True)]), device=dev)).float()
    # check: the canonical reference window reproduces the stored site features of the annotated donor
    Fs0 = al.standardized_features(F, sites, 0)
    k_site = sites.index[(sites.gene == "ENSG00000078018") & (sites.type == "donor") & (sites.pos == DONOR)][0]
    feat_check = float(np.abs(feats[2].cpu().numpy() - Fs0[k_site]).max())
    base = X_cond[train].mean(0, keepdims=True)
    groups = {"neuron_all_celltypes": ct.system.values == "neuron",
              "neuron_and_sensory_training": np.isin(ct.system.values, ["neuron", "sensory neuron"]) & train}
    A = {gname: [] for gname in groups}; LG = {gname: [] for gname in groups}; Dg = {gname: [] for gname in groups}
    Xd = X_cond.astype(np.float64); bd = base[0].astype(np.float64)
    for seed in range(1, 21):
        model = al.load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx, dev)
        with torch.no_grad():
            h = model.site(feats); H = torch.cat([h, torch.ones_like(h[:, :1])], 1).cpu().numpy().astype(np.float64)  # [4, 33]
        M = al.ig_matrices(model, X_cond, base, dev, steps=64); J = al.local_jacobian(model, X_cond, dev); Gv = al.g_values(model, X_cond, dev)
        Mc = M - M[train].mean(0, keepdims=True)
        D = H @ Gv.T; Dc = D - D[:, train].mean(1, keepdims=True)
        for gname, gm in groups.items():
            a = np.einsum("lk,kd->ld", H, Mc[gm].mean(0))
            A[gname].append(al.rbp_level(a, nr))
            q = (J[gm] * (Xd[gm] - bd)[:, None, :]).mean(0)
            LG[gname].append(al.rbp_level(H @ q, nr))
            Dg[gname].append(Dc[:, gm].mean(1))
    res = dict(feature_check_max_abs_diff_canonical_ref=feat_check, groups={})
    sets = json.loads((OUT / "sets.json").read_text())
    nb = sets["neurons"]["NOVA1"]
    res["base_rate_native_neuron_sites"] = dict(n_sites=sets["n_sites"]["neurons"], **nb,
                                                between_seed_spearman_same_site_mean=sets["neurons"]["between_seed_spearman_same_site_mean"],
                                                half_ensemble_spearman_same_site_median=sets["neurons"]["half_ensemble_spearman_same_site_median"],
                                                between_site_spearman_mean=sets["neurons"]["between_site_spearman_mean"],
                                                most_frequent_top10=sets["neurons"]["most_frequent_top10"])
    for gname in groups:
        As = np.array(A[gname]); LGs = np.array(LG[gname]); Ds = np.array(Dg[gname])  # [20, 4, nr], [20, 4]
        out = {}
        variants = {lab: (As[:, k], LGs[:, k], Ds[:, k]) for k, lab in enumerate(labels)}
        variants["cryptic_alt_minus_ref"] = (As[:, 1] - As[:, 0], LGs[:, 1] - LGs[:, 0], Ds[:, 1] - Ds[:, 0])
        variants["canonical_alt_minus_ref"] = (As[:, 3] - As[:, 2], LGs[:, 3] - LGs[:, 2], Ds[:, 3] - Ds[:, 2])
        for lab, (a, lg, d) in variants.items():
            am, lgm = a.mean(0), lg.mean(0)
            out[lab] = dict(
                predicted_centred_deviation_in_group=float(d.mean()), predicted_per_seed_sd=float(d.std()),
                nova1_value=float(am[k_nova]), nova1_rank_abs=int(ranks_abs(am)[k_nova]), nova1_rank_signed=int(ranks_signed(am)[k_nova]),
                nova1_per_seed_rank_abs=[int(ranks_abs(x)[k_nova]) for x in a],
                nova1_per_seed_rank_signed=[int(ranks_signed(x)[k_nova]) for x in a],
                nova1_per_seed_sign=[int(np.sign(x[k_nova])) for x in a],
                half_ensemble_spearman=float(spearmanr(a[:10].mean(0), a[10:].mean(0))[0]),
                seed_pairwise_spearman_mean=float(np.mean([spearmanr(a[i], a[j])[0] for i in range(20) for j in range(i + 1, 20)])),
                top10_abs=[(names[j], round(float(am[j]), 4)) for j in np.argsort(-np.abs(am))[:10]],
                local_gradxinput_nova1_rank_abs=int(ranks_abs(lgm)[k_nova]), local_gradxinput_nova1_value=float(lgm[k_nova]),
                local_gradxinput_top10_abs=[(names[j], round(float(lgm[j]), 4)) for j in np.argsort(-np.abs(lgm))[:10]],
                sum_attribution=float(am.sum()))
        res["groups"][gname] = out
        for lab, v in out.items():
            print(gname, lab, json.dumps({k: v[k] for k in ("predicted_centred_deviation_in_group", "nova1_value", "nova1_rank_abs", "nova1_rank_signed",
                                                          "half_ensemble_spearman", "seed_pairwise_spearman_mean", "local_gradxinput_nova1_rank_abs")}), flush=True)
            print("     per-seed |rank|", v["nova1_per_seed_rank_abs"], "signs", v["nova1_per_seed_sign"], flush=True)
            print("     top10", v["top10_abs"], flush=True)
    print("feature check", feat_check)
    (OUT / "map2_vs_baserate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
