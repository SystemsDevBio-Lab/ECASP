#!/usr/bin/env python3
"""Positive controls, part 2: base rates. Is a regulator's high attribution specific to its targets, or does the same
RBP rank high for every site whose deviation the model predicts in that tissue?

Sites: alternative sites (pooled usage over training cell types within [0.02, 0.98]) on the chromosomes no fold-0 model
fitted (test chr1/3/5/7/9, validation chr6/11, fold-0 chr2/13/20), covered (>= 30 spanning reads) in >= 2 cell types of
the group, >= 5 cell types outside it and >= 3 training cell types. Models: the 20 fold-0 seeds.
Groups: epithelia (epidermis + endoderm), neurons (neuron + sensory neuron), splanchnic LPM, and the 15 training cell
types with the highest QKI z.
Per site and group: observed centred logit deviation, group minus others (one-sided Mann-Whitney both ways), predicted
effect (20-seed mean), integrated-gradient attribution (64 steps from the mean training condition, centred on covered
training cell types, averaged over the group's training cell types, RBP level), and local gradient x input.
Reported:
  1. base rates: for each key RBP, fraction of sites where it is top 10 by |attribution| (20-seed mean and single seeds),
     split by observed switch (up, down, none)
  2. SRRM4 microexon set (3-27 nt internal exons): same ranks for microexons with a significant neuron-up switch,
     against other neuron-up sites
  3. NOVA1 base rate in neurons (the MAP2 claim), by both attribution methods
  4. site specificity against seed stability: Spearman between attribution vectors of different sites (signs aligned to
     the predicted deviation) and between seeds for the same site
  5. input-magnitude effect: Spearman between |attribution| and |mean z in the group| across RBPs
  6. how far the condition network moved from its initialization (reconstructed with the trainer's seed)
Outputs (round2/explain/known/): sets.json, sites_<group>.tsv.gz
Usage: python explain_known_sets.py --gpu 1
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import EPS, FOLDS, MIN_MEAN, R2, Deviation, load, logit_u  # noqa: E402
import attrib_lib as al  # noqa: E402
from explain_known import NEU, EPI, SPL, TEST, VAL, rbp_modules  # noqa: E402

OUT = R2 / "explain/known"
KEY = {"epithelia": ["ESRP1", "ESRP2", "RBFOX2", "QKI", "PTBP1", "NOVA1"],
       "neurons": ["SRRM4", "SRRM3", "PTBP1", "PTBP2", "NOVA1", "NOVA2", "RBFOX1", "RBFOX3", "ELAVL3", "ELAVL4", "CELF4"],
       "splanchnic_LPM": ["RBPMS", "RBM20", "RBM24", "MBNL1", "CELF1", "QKI", "PTBP1"],
       "QKI_top": ["QKI", "PTBP1", "RBPMS"]}


def parse_gff_exons(gene_ids):
    """Internal exons (start, end) per gene from treatment.gff3."""
    want = set(gene_ids); tx2g, ex = {}, {}
    for line in open("/home2/xyf/project/OpenSpliceAI/redesign_20261008/annotation/treatment.gff3"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        if f[2] in ("mRNA", "transcript"):
            a = dict(kv.split("=", 1) for kv in f[8].split(";") if "=" in kv)
            if a["Parent"] in want:
                tx2g[a["ID"]] = a["Parent"]
        elif f[2] == "exon":
            par = f[8].split("Parent=", 1)[1].split(";", 1)[0]
            if par in tx2g:
                ex.setdefault(par, []).append((int(f[3]), int(f[4])))
    out = {}
    for t, e in ex.items():
        e = sorted(e)
        for s_, e_ in e[1:-1]:
            out.setdefault(tx2g[t], set()).add((s_, e_))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values.astype(bool); C = len(ct)
    L = logit_u(R, N)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = list(e["rbp_names"]); nr = len(names); zct = e["z"][:C].astype(np.float64)
    label_mod, Cz = rbp_modules(zct[train], names)
    base = X_cond[train].mean(0, keepdims=True)
    chrom = sites.chrom.values
    unfit = np.isin(chrom, TEST + VAL + FOLDS[0])
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    cov = N >= MIN_MEAN
    covt = cov & train[None]
    systems = ct.system.values
    groups = {"epithelia": np.isin(systems, EPI), "neurons": np.isin(systems, NEU), "splanchnic_LPM": np.isin(systems, SPL)}
    q = names.index("QKI"); order = np.argsort(-np.where(train, zct[:, q], -np.inf)); gq = np.zeros(C, bool); gq[order[:15]] = True
    groups["QKI_top"] = gq
    sel = {g: np.nonzero(unfit & alt & ((cov & m[None]).sum(1) >= 2) & ((cov & ~m[None]).sum(1) >= 5) & (covt.sum(1) >= 3))[0]
           for g, m in groups.items()}
    allidx = np.unique(np.concatenate(list(sel.values())))
    print({g: len(v) for g, v in sel.items()}, "union", len(allidx), flush=True)
    pos = {s: k for k, s in enumerate(allidx)}
    # observed deviations centred on covered training cell types
    with np.errstate(all="ignore"):
        obs = L[allidx] - np.nanmean(np.where(covt[allidx], L[allidx], np.nan), 1, keepdims=True)
    Fs = al.standardized_features(F, sites, 0)
    Xt = torch.as_tensor(X_cond, device=dev); bt = torch.as_tensor(base, device=dev)
    covt_t = torch.as_tensor(covt[allidx].astype(np.float32), device=dev)
    seeds = list(range(1, 21))
    A = {g: np.zeros((len(seeds), len(v), nr), np.float32) for g, v in sel.items()}
    LG = {g: np.zeros((len(seeds), len(v), nr), np.float32) for g, v in sel.items()}
    Dc_all = np.zeros((len(seeds), len(allidx), C), np.float32)
    init_diag = []
    for si, seed in enumerate(seeds):
        path = R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt"
        model = al.load_film(path, F.shape[1], X_cond.shape[1], C, n_sys, sys_idx, dev)
        M = torch.as_tensor(al.ig_matrices(model, X_cond, base, dev, steps=64), device=dev, dtype=torch.float32)  # [C,33,d]
        J = torch.as_tensor(al.local_jacobian(model, X_cond, dev), device=dev, dtype=torch.float32)
        Gv = al.g_values(model, X_cond, dev)
        H = al.site_h(model, Fs, allidx, dev)
        D = H @ Gv.T
        with np.errstate(all="ignore"):
            Dc_all[si] = D - np.nanmean(np.where(covt[allidx], D, np.nan), 1, keepdims=True)
        Ht = torch.as_tensor(H, device=dev, dtype=torch.float32)
        Mflat = M.reshape(C, -1)
        for g, v in sel.items():
            gm = torch.as_tensor(groups[g] & train, device=dev)
            MG = M[gm].mean(0)  # [33, d]
            QG = (J[gm] * (Xt[gm] - bt)[:, None, :]).mean(0)  # local gradient x input, averaged over the group
            rows = torch.as_tensor([pos[s] for s in v], device=dev)
            for s0 in range(0, len(v), 1500):
                r_ = rows[s0:s0 + 1500]
                cv = covt_t[r_]; Mc = (cv @ Mflat / cv.sum(1, keepdim=True)).reshape(len(r_), 33, -1)
                a = torch.einsum("bk,bkd->bd", Ht[r_], MG[None] - Mc)
                A[g][si, s0:s0 + len(r_)] = (a[:, :nr] + a[:, nr:]).cpu().numpy()
                lg = Ht[r_] @ QG
                LG[g][si, s0:s0 + len(r_)] = (lg[:, :nr] + lg[:, nr:]).cpu().numpy()
        # initialization of this seed, reconstructed as in round2_train.main (torch.manual_seed before construction)
        torch.manual_seed(seed)
        m0 = Deviation("film", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx)
        W0 = m0.cond[1].weight.detach().numpy(); W = model.cond[1].weight.detach().cpu().numpy()
        S0 = m0.site.net[0].weight.detach().numpy(); S = model.site.net[0].weight.detach().cpu().numpy()
        init_diag.append(dict(seed=seed,
                              cond_first_layer_relative_change=float(np.linalg.norm(W - W0) / np.linalg.norm(W0)),
                              cond_first_layer_corr_with_init=float(np.corrcoef(W.ravel(), W0.ravel())[0, 1]),
                              site_first_layer_relative_change=float(np.linalg.norm(S - S0) / np.linalg.norm(S0)),
                              site_first_layer_corr_with_init=float(np.corrcoef(S.ravel(), S0.ravel())[0, 1])))
        print(f"seed {seed} done; init diag {init_diag[-1]}", flush=True)
        del M, J
    res = dict(n_sites={g: int(len(v)) for g, v in sel.items()}, initialization=init_diag)
    # microexons (SRRM4 literature set)
    gene_ex = parse_gff_exons(set(sites.gene.values[sel["neurons"]]))
    micro = set()
    for gid, exs in gene_ex.items():
        for s_, e_ in exs:
            if 3 <= e_ - s_ + 1 <= 27:
                micro.add((gid, s_)); micro.add((gid, e_))
    is_micro = np.array([(sites.gene.values[s], sites.pos.values[s]) in micro for s in sel["neurons"]])
    out_tabs = {}
    for g, v in sel.items():
        rows = np.array([pos[s] for s in v])
        m = groups[g]
        ob = obs[rows]; Dm = Dc_all[:, rows].mean(0)
        eff = np.full(len(v), np.nan); pu = np.full(len(v), np.nan); pdn = np.full(len(v), np.nan)
        for k in range(len(v)):
            cvk = cov[v[k]]
            a_, b_ = ob[k][cvk & m], ob[k][cvk & ~m]
            eff[k] = a_.mean() - b_.mean()
            pu[k] = mannwhitneyu(a_, b_, alternative="greater").pvalue; pdn[k] = mannwhitneyu(a_, b_, alternative="less").pvalue
        peff = np.array([Dm[k][cov[v[k]] & m].mean() - Dm[k][cov[v[k]] & ~m].mean() for k in range(len(v))])
        cat = np.where(pu < 0.05, "up", np.where(pdn < 0.05, "down", "none"))
        Ae = A[g].mean(0); LGe = LG[g].mean(0)
        ranks = np.argsort(np.argsort(-np.abs(Ae), 1), 1) + 1  # [sites, nr]
        ranks_lg = np.argsort(np.argsort(-np.abs(LGe), 1), 1) + 1
        seed_ranks = np.argsort(np.argsort(-np.abs(A[g]), 2), 2) + 1  # [seeds, sites, nr]
        zG = zct[m & train].mean(0)
        summ = dict(n=int(len(v)), n_up=int((cat == "up").sum()), n_down=int((cat == "down").sum()), n_none=int((cat == "none").sum()),
                    pred_effect_vs_obs_effect_spearman=float(spearmanr(peff, eff)[0]),
                    sign_agreement_pred_obs_on_switch_sites=float(np.mean(np.sign(peff[cat != "none"]) == np.sign(eff[cat != "none"]))))
        key = {}
        for r in KEY[g]:
            k = names.index(r)
            d = dict(mean_z_in_group=float(zG[k]), module=int(label_mod[k]), module_size=int((label_mod == label_mod[k]).sum()))
            for c_ in ("up", "down", "none", "all"):
                mk = np.ones(len(v), bool) if c_ == "all" else cat == c_
                if mk.sum() == 0:
                    continue
                d[c_] = dict(n=int(mk.sum()),
                             top10_ensemble=float(np.mean(ranks[mk, k] <= 10)),
                             top10_single_seed=float(np.mean(seed_ranks[:, mk, k] <= 10)),
                             median_rank_ensemble=float(np.median(ranks[mk, k])),
                             positive_attribution_fraction=float(np.mean(Ae[mk, k] > 0)),
                             top10_local_gradxinput=float(np.mean(ranks_lg[mk, k] <= 10)))
            key[r] = d
        summ["key_rbps"] = key
        # RBPs most often top 10 (ensemble), all sites
        cnt = Counter(); [cnt.update([names[j] for j in np.argsort(-np.abs(Ae[s]))[:10]]) for s in range(len(v))]
        summ["most_frequent_top10"] = [(n_, round(c_ / len(v), 3)) for n_, c_ in cnt.most_common(15)]
        cnt = Counter(); [cnt.update([names[j] for j in np.argsort(-np.abs(LGe[s]))[:10]]) for s in range(len(v))]
        summ["most_frequent_top10_local_gradxinput"] = [(n_, round(c_ / len(v), 3)) for n_, c_ in cnt.most_common(15)]
        # input-magnitude effect
        summ["spearman_abs_attribution_vs_abs_group_z_median_over_sites"] = float(np.median([spearmanr(np.abs(Ae[s]), np.abs(zG))[0] for s in range(len(v))]))
        summ["spearman_abs_attribution_vs_abs_group_z_mean_attribution"] = float(spearmanr(np.abs(Ae).mean(0), np.abs(zG))[0])
        summ["rbps_by_abs_group_z_top10"] = [(names[j], round(float(zG[j]), 2)) for j in np.argsort(-np.abs(zG))[:10]]
        # site specificity vs seed stability (300 sites with the largest predicted effect)
        rng = np.random.default_rng(0)
        big = np.argsort(-np.abs(peff))[:300]
        sgn = np.sign(Ae[big].sum(1))[:, None]
        V = Ae[big] * sgn
        pairs = rng.choice(len(big), (2000, 2))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        summ["between_site_spearman_mean"] = float(np.mean([spearmanr(V[a], V[b])[0] for a, b in pairs[:1000]]))
        within = []
        for s in big[:100]:
            As_ = A[g][:, s]
            within.append(np.mean([spearmanr(As_[a], As_[b])[0] for a in range(20) for b in range(a + 1, 20)]))
        summ["between_seed_spearman_same_site_mean"] = float(np.mean(within))
        hs = [spearmanr(A[g][:10, s].mean(0), A[g][10:, s].mean(0))[0] for s in big[:100]]
        summ["half_ensemble_spearman_same_site_median"] = float(np.median(hs))
        if g == "neurons":
            k4 = names.index("SRRM4"); k3 = names.index("SRRM3"); kn = names.index("NOVA1")
            mic_up = is_micro & (cat == "up"); oth_up = ~is_micro & (cat == "up")
            mm = label_mod[k4]
            modA = np.stack([Ae[:, label_mod == j].sum(1) for j in range(1, label_mod.max() + 1)], 1)
            mod_rank = np.argsort(np.argsort(-np.abs(modA), 1), 1) + 1
            summ["microexons"] = dict(
                n_microexon_sites=int(is_micro.sum()), n_up=int(mic_up.sum()), n_down=int((is_micro & (cat == "down")).sum()),
                SRRM4_top10_microexon_up=float(np.mean(ranks[mic_up, k4] <= 10)) if mic_up.any() else None,
                SRRM4_top10_other_up=float(np.mean(ranks[oth_up, k4] <= 10)),
                SRRM4_median_rank_microexon_up=float(np.median(ranks[mic_up, k4])) if mic_up.any() else None,
                SRRM4_median_rank_other_up=float(np.median(ranks[oth_up, k4])),
                SRRM4_positive_fraction_microexon_up=float(np.mean(Ae[mic_up, k4] > 0)) if mic_up.any() else None,
                SRRM3_top10_microexon_up=float(np.mean(ranks[mic_up, k3] <= 10)) if mic_up.any() else None,
                SRRM4_module=int(mm), SRRM4_module_members=[names[j] for j in np.nonzero(label_mod == mm)[0]],
                SRRM4_module_top3_microexon_up=float(np.mean(mod_rank[mic_up, mm - 1] <= 3)) if mic_up.any() else None,
                SRRM4_module_top3_other_up=float(np.mean(mod_rank[oth_up, mm - 1] <= 3)),
                SRRM4_module_positive_microexon_up=float(np.mean(modA[mic_up, mm - 1] > 0)) if mic_up.any() else None,
                observed_effect_median_microexon_up=float(np.median(eff[mic_up])) if mic_up.any() else None,
                predicted_effect_median_microexon_up=float(np.median(peff[mic_up])) if mic_up.any() else None,
                predicted_effect_positive_fraction_microexon_up=float(np.mean(peff[mic_up] > 0)) if mic_up.any() else None,
                data_association_SRRM4_rank_median_microexon_up=None)
            # data association ranks for the microexon up-switch sites
            if mic_up.any():
                da = []
                for s in np.nonzero(mic_up)[0]:
                    cvk = covt[v[s]]
                    r_all = np.nan_to_num([np.corrcoef(ob[s][cvk], zct[cvk, j])[0, 1] for j in range(nr)])
                    da.append(int((np.abs(r_all) > abs(r_all[k4])).sum()) + 1)
                summ["microexons"]["data_association_SRRM4_rank_median_microexon_up"] = float(np.median(da))
                summ["microexons"]["data_association_SRRM4_top10_fraction_microexon_up"] = float(np.mean(np.array(da) <= 10))
            summ["NOVA1"] = dict(
                top10_ensemble_all=float(np.mean(ranks[:, kn] <= 10)), top10_single_seed_all=float(np.mean(seed_ranks[:, :, kn] <= 10)),
                top10_local_gradxinput_all=float(np.mean(ranks_lg[:, kn] <= 10)),
                median_rank_ensemble=float(np.median(ranks[:, kn])),
                seeds_with_top11_per_site_median=float(np.median((seed_ranks[:, :, kn] <= 11).sum(0))),
                fraction_sites_with_at_least_4_of_20_seeds_top11=float(np.mean((seed_ranks[:, :, kn] <= 11).sum(0) >= 4)))
        res[g] = summ
        out_tabs[g] = pd.DataFrame(dict(site=v, gene=sites.gene.values[v], chrom=chrom[v], pos=sites.pos.values[v], type=sites.type.values[v],
                                        observed_effect=eff, p_up=pu, p_down=pdn, category=cat, predicted_effect=peff,
                                        microexon=is_micro if g == "neurons" else False,
                                        **{f"rank_{r}": ranks[:, names.index(r)] for r in KEY[g]},
                                        **{f"attr_{r}": Ae[:, names.index(r)] for r in KEY[g]}))
        out_tabs[g].to_csv(OUT / f"sites_{g}.tsv.gz", sep="\t", index=False, float_format="%.4g")
        print(g, json.dumps({k_: v_ for k_, v_ in summ.items() if k_ != "key_rbps"}, default=str)[:3000], flush=True)
        for r, d in key.items():
            print("   ", r, json.dumps(d), flush=True)
    (OUT / "sets.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
