#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T: are the neuron attributions reproducible at the level of co-expression modules or
principal directions of RBP expression, where single RBPs were not (case_map2_ensemble.py: half-ensemble Spearman 0.078)?

Sites: cryptic donor 209,696,349 and canonical donor 209,696,350, reference and alternative sequence; site features from
the frozen round-1 trunk (round2_trunk.TrunkFeatures, fold-0 standardization). Models: fold-0 FiLM deviation parts v2
seeds 1-20 (chr2 never seen), the same seeds rebuilt untrained (torch.manual_seed(seed)), and, as a secondary check,
folds 1-4 seeds 1-3 (chr2 in their training chromosomes; same initial weights as fold-0 seeds 1-3, so they are compared
with fold-0 seeds 4-20). Attribution targets (centred over all training cell types and averaged over the 10 neuron cell
types, as in case_map2_ensemble.py):
  cryptic_alt     centred deviation of the cryptic donor on the alternative sequence (the earlier target)
  cryptic_effect  alternative minus reference centred deviation at the cryptic donor (what the variant changes)
  canonical_effect  the same at the canonical donor
Units and attribution method: those of explain_modules.py (integrated gradients, 64 steps from the mean training
condition; RBP, module sums, rotated principal directions). Output: R2/explain/modules/map2_levels.json
Usage: python explain_modules_map2.py --gpu 1
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, FOLDS, R2  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
from attrib_lib import load_film  # noqa: E402
from explain_modules import path_jacobian, unit_matrices, CUTS  # noqa: E402

CHROM, VPOS, ALT, DONOR, CRYPTIC = "chr2", 209696351, "T", 209696350, 209696349
OUT = R2 / "explain/modules"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values
    neuron = ct.system.values == "neuron"
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()

    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    with torch.no_grad():  # rows: cryptic ref, cryptic alt, canonical ref, canonical alt
        feats = trunk(torch.as_tensor(np.stack([win(CRYPTIC, False), win(CRYPTIC, True), win(DONOR, False), win(DONOR, True)]), device=dev)).float()
    # check: trunk features of the canonical donor (reference) equal the stored site features
    row = np.nonzero((sites.chrom.values == CHROM) & (sites.pos.values == DONOR) & (sites.type.values == "donor"))[0]
    feat_check = float(np.abs(feats[2].cpu().numpy() - (F[row[0]] - mu) / sd).max()) if len(row) else None

    u = np.load(OUT / "units.npz", allow_pickle=True)
    names = list(u["rbp_names"]); n = len(names); groups = json.loads(str(u["groups"])); V = torch.as_tensor(u["V"], device=dev)
    mods = [torch.as_tensor(np.eye(K)[u[f"labels{K}"]], device=dev) for K in CUTS]
    lev = {"rbp": np.arange(n)}
    for K in CUTS:
        a, b = groups[f"mod{K}"]; lev[f"mod{K}"] = np.arange(a, b)
    a = groups["pcrot"][0]
    for k in (5, 10, 20, 40):
        lev[f"pcrot{k}"] = np.arange(a, a + k)
    base = X_cond[train].mean(0)
    dX = torch.as_tensor(X_cond - base[None], device=dev, dtype=torch.float64)
    wtr = torch.as_tensor(train / train.sum(), device=dev, dtype=torch.float64)
    wne = torch.as_tensor(neuron / neuron.sum(), device=dev, dtype=torch.float64)
    Xt = torch.as_tensor(X_cond, device=dev)

    def attributions(model):
        with torch.no_grad():
            h = model.site(feats)
        H = torch.cat([h, torch.ones_like(h[:, :1])], 1).double()  # [4, 33]
        U = unit_matrices(path_jacobian(model, X_cond, base, dev), dX, V, mods, n)  # [C, 33, units]
        P = torch.einsum("ik,cku->icu", H, U)
        A = P - torch.einsum("c,icu->iu", wtr, P)[:, None]  # centred over all training cell types
        An = torch.einsum("c,icu->iu", wne, A)  # neuron mean [4, units]
        with torch.no_grad():
            D = model(feats, Xt).double(); Dc = D - (D * wtr[None]).sum(1, keepdim=True)
        dn = (Dc * wne[None]).sum(1)
        T = {"cryptic_alt": An[1], "cryptic_effect": An[1] - An[0], "canonical_effect": An[3] - An[2]}
        d = {"cryptic_alt": dn[1], "cryptic_effect": dn[1] - dn[0], "canonical_effect": dn[3] - dn[2]}
        return {k: v.cpu().numpy() for k, v in T.items()}, {k: float(v) for k, v in d.items()}

    runs = {}
    for seed in range(1, 21):
        m = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], len(ct), n_sys, sys_idx, dev)
        runs[("trained", 0, seed)] = attributions(m)
        torch.manual_seed(seed)
        m0 = Deviation("film", 384, X_cond.shape[1], len(ct), n_sys, sys_idx).to(dev).eval()
        runs[("untrained", 0, seed)] = attributions(m0)
    for f in (1, 2, 3, 4):
        for seed in (1, 2, 3):
            m = load_film(R2 / f"runs/film_embed_fold{f}_seed{seed}_v2.pt", 384, X_cond.shape[1], len(ct), n_sys, sys_idx, dev)
            runs[("trained", f, seed)] = attributions(m)

    sp = lambda x, y: float(spearmanr(x, y)[0])  # noqa: E731
    rank_of = lambda v, i: int((v > v[i]).sum()) + 1  # noqa: E731
    nova = names.index("NOVA1")
    pc_a = groups["pcrot"][0]
    res = {"trunk_feature_check_max_abs_diff_canonical_ref": feat_check, "targets": {}}
    for tgt in ("cryptic_alt", "cryptic_effect", "canonical_effect"):
        Atr = np.array([runs[("trained", 0, s)][0][tgt] for s in range(1, 21)])
        Aun = np.array([runs[("untrained", 0, s)][0][tgt] for s in range(1, 21)])
        Afo = np.array([runs[("trained", f, s)][0][tgt] for f in (1, 2, 3, 4) for s in (1, 2, 3)])
        dtr = np.array([runs[("trained", 0, s)][1][tgt] for s in range(1, 21)])
        dfo = np.array([runs[("trained", f, s)][1][tgt] for f in (1, 2, 3, 4) for s in (1, 2, 3)])
        r = {"neuron_centred_deviation_fold0_seeds": dtr.round(4).tolist(), "neuron_centred_deviation_folds1_4": dfo.round(4).tolist(),
             "levels": {}}
        for L, idx in lev.items():
            X, XU, XF = Atr[:, idx], Aun[:, idx], Afo[:, idx]
            d = {"half_spearman": sp(X[:10].mean(0), X[10:].mean(0)),
                 "pair_spearman_mean": float(np.mean([sp(X[i], X[j]) for i, j in combinations(range(20), 2)])),
                 "trained_vs_untrained_same_seed_spearman_mean": float(np.mean([sp(X[i], XU[i]) for i in range(20)])),
                 "learned_change_half_spearman": sp((X - XU)[:10].mean(0), (X - XU)[10:].mean(0)),
                 "folds1_4_vs_fold0_seeds4_20_spearman": sp(XF.mean(0), X[3:].mean(0)),
                 "folds1_4_vs_fold0_seeds1_3_same_init_spearman": sp(XF.mean(0), X[:3].mean(0))}
            if L.startswith("mod"):
                K = int(L[3:]); k = int(u[f"labels{K}"][nova])
                v = X[:, k]; full = X.mean(0)
                mem = [names[i] for i in np.nonzero(u[f"labels{K}"] == k)[0]]
                d["nova1_module"] = {"members": mem if len(mem) <= 40 else mem[:40] + ["..."], "size": len(mem),
                                     "value_mean": float(v.mean()), "seeds_positive": int((v > 0).sum()),
                                     "rank_full": rank_of(full, k), "rank_per_seed": [rank_of(x, k) for x in X],
                                     "folds1_4_positive_models": int((XF[:, k] > 0).sum())}
                kn = int(u[f"labels{K}"][names.index("ELAVL4")])
                if kn != k:
                    vn = X[:, kn]
                    d["elavl_srrm4_module"] = {"size": int((u[f"labels{K}"] == kn).sum()), "value_mean": float(vn.mean()), "seeds_positive": int((vn > 0).sum()),
                                               "rank_full": rank_of(full, kn), "folds1_4_positive_models": int((XF[:, kn] > 0).sum())}
                order = np.argsort(-np.abs(full))[:3]
                d["largest_modules"] = [{"module": int(j), "size": int((u[f"labels{K}"] == j).sum()), "value_mean": float(full[j]),
                                         "seeds_same_sign": int((np.sign(X[:, j]) == np.sign(full[j])).sum()),
                                         "folds1_4_same_sign_models": int((np.sign(XF[:, j]) == np.sign(full[j])).sum()),
                                         "members_first": [names[i] for i in np.nonzero(u[f"labels{K}"] == j)[0]][:12]} for j in order]
            if L == "rbp":
                full = X.mean(0)
                d["nova1"] = {"rank_full": rank_of(full, nova), "rank_half1": rank_of(X[:10].mean(0), nova), "rank_half2": rank_of(X[10:].mean(0), nova),
                              "rank_per_seed": [rank_of(x, nova) for x in X], "value_mean": float(full[nova]), "seeds_positive": int((X[:, nova] > 0).sum())}
                d["top10_full"] = [names[i] for i in np.argsort(-full)[:10]]
                # direction-aware: contribution toward the ensemble's predicted neuron effect (rank 1 = largest contributor)
                sg = float(np.sign(dtr.mean()))
                Xd, XFd, XUd = X * sg, XF * sg, XU * sg
                fd = Xd.mean(0)
                top = list(np.argsort(-fd)[:10])
                d["toward_effect"] = {
                    "effect_sign": sg,
                    "nova1": {"rank_full": rank_of(fd, nova), "rank_half1": rank_of(Xd[:10].mean(0), nova), "rank_half2": rank_of(Xd[10:].mean(0), nova),
                              "rank_per_seed": [rank_of(x, nova) for x in Xd], "seeds_in_top10": int(sum(rank_of(x, nova) <= 10 for x in Xd)),
                              "seeds_in_top36": int(sum(rank_of(x, nova) <= 36 for x in Xd)),
                              "rank_folds1_4_average": rank_of(XFd.mean(0), nova), "rank_fold0_seeds4_20": rank_of(Xd[3:].mean(0), nova),
                              "rank_per_fold_model": [rank_of(x, nova) for x in XFd],
                              "rank_untrained_average": rank_of(XUd.mean(0), nova), "rank_per_untrained_seed": [rank_of(x, nova) for x in XUd],
                              "share_of_effect": float(fd[nova] / abs(dtr.mean()))},
                    "top10": [{"rbp": names[i], "rank_half1": rank_of(Xd[:10].mean(0), i), "rank_half2": rank_of(Xd[10:].mean(0), i),
                               "rank_folds1_4_average": rank_of(XFd.mean(0), i), "rank_fold0_seeds4_20": rank_of(Xd[3:].mean(0), i),
                               "seeds_in_top36": int(sum(rank_of(x, i) <= 36 for x in Xd)), "share_of_effect": float(fd[i] / abs(dtr.mean()))} for i in top]}
                np.savez_compressed(OUT / f"map2_{tgt}_rbp.npz", trained=X, untrained=XU, folds1_4=XF, names=np.array(names), deviation=dtr)
            if L == "pcrot10":
                full = X.mean(0)
                d["per_direction"] = [{"pc": k + 1, "value_mean": float(full[k]), "seeds_same_sign": int((np.sign(X[:, k]) == np.sign(full[k])).sum()),
                                       "folds1_4_same_sign_models": int((np.sign(XF[:, k]) == np.sign(full[k])).sum()),
                                       "untrained_value_mean_abs": float(np.abs(XU[:, k]).mean())} for k in range(10)]
                rest = Atr[:, pc_a + 40]
                d["pc_rest_value_mean"] = float(rest.mean())
            r["levels"][L] = d
        res["targets"][tgt] = r
    (OUT / "map2_levels.json").write_text(json.dumps(res, indent=1))
    for tgt, r in res["targets"].items():
        print(f"== {tgt}: neuron centred deviation, fold-0 seeds mean {np.mean(r['neuron_centred_deviation_fold0_seeds']):+.4f} "
              f"(positive in {int((np.array(r['neuron_centred_deviation_fold0_seeds']) > 0).sum())}/20)")
        for L, d in r["levels"].items():
            print(f"   {L:8s} half {d['half_spearman']:+.3f} pair {d['pair_spearman_mean']:+.3f} trained~untrained {d['trained_vs_untrained_same_seed_spearman_mean']:+.3f} "
                  f"learned-half {d['learned_change_half_spearman']:+.3f} folds1-4~fold0(4-20) {d['folds1_4_vs_fold0_seeds4_20_spearman']:+.3f}")
    print("feature check", feat_check)


if __name__ == "__main__":
    main()
