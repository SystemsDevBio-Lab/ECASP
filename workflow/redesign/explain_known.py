#!/usr/bin/env python3
"""Positive controls for gradient attribution: literature regulator -> target exon pairs.

Question: where the regulator of a tissue-specific splicing event is established, does the round-2 FiLM deviation part
(a) see the switch in the data, (b) predict it at a chromosome it never fitted, and (c) name the regulator (or its
co-expression module) with the right sign, stably across seeds, through integrated gradients over the condition vector?

Cases (CASES below) were chosen from the literature, then mapped to GRCh38 exons of annotation/treatment.gff3; the site
used is the exon's acceptor (exon boundary nucleotide, as in usage/sites.tsv). Classical exons that are absent from the
long-read site table, or have too few reads, are listed in UNTESTABLE with the reason.

For a case with site i, relevant cell types G (training cell types of the named systems, or the regulator's top cell
types), direction d (+1: the regulator promotes use of the site, -1: it represses it):
  coverage      cell types with >= 30 spanning reads (the trainer's centring threshold); the count with >= 150 is reported
  observed      centred deviation = clipped logit usage minus its mean over covered training cell types
  expected sign E = d * sign(mean z of the regulator over G): the sign the regulator's contribution should have in G,
                and the sign the observed deviation in G should have if the regulator drives it
  data switch   covered cell types in G vs other covered cell types: one-sided Mann-Whitney test in direction E
  prediction    centred predicted deviation from models that never fitted the chromosome; Pearson r across covered
                cell types; difference G minus others
  attribution   integrated gradients from the mean training condition (64 steps), centred on the covered training cell
                types and averaged over G: A = h_i . (mean_G M(c) - mean_cov M(c)); RBP level = system + cell-type entries
  ranks         by |A| among 356 RBPs; sign check against E; per-seed ranks, signs; pairwise seed Spearman
  module        average-linkage clustering of RBP z across training cell types (1 - Pearson r, cut at 0.5); module
                attribution = sum over members; rank by |value| among modules
  base rate     the same attribution at alternative sites on chromosomes the same models never fitted (same group,
                same coverage rule): how often the regulator is top 10 there, and the percentile of the case's signed
                attribution (E x value) among them; "specific" = percentile >= 0.95
  baselines     data association (Pearson r between observed deviation and each RBP's z over covered training cell
                types; ranks of the regulator), and local gradient x input at the G cell types (the manuscript's
                "gradient x standardized expression")
Models: chromosomes never fitted by fold-0 models (test chr1/3/5/7/9, validation chr6/11, fold-0 chr2/13/20) use the 20
fold-0 seeds, plus the 3 final2 seeds as a second check for test/validation chromosomes; other chromosomes use the 3
seeds of their fold.
Outputs (round2/explain/known/): cases.json, cases_summary.tsv, celltypes_<case>.tsv, modules.json
Usage: python explain_known.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import EPS, FOLDS, MIN_EVAL, MIN_MEAN, R2, load, logit_u  # noqa: E402
import attrib_lib as al  # noqa: E402

OUT = R2 / "explain/known"
TEST = ["chr1", "chr3", "chr5", "chr7", "chr9"]
VAL = ["chr6", "chr11"]
EPI, NEU, SPL = ["epidermis", "endoderm"], ["neuron", "sensory neuron"], ["splanchnic LPM"]

CASES = [
    dict(id="ESRP_ENAH_11a", family=["ESRP1", "ESRP2"], gene="ENSG00000154380", symbol="ENAH", exon=(225504991, 225505053),
         direction=+1, group=("systems", EPI),
         event="ENAH exon 11a (63 nt), epithelial-specific", ref="Warzecha 2009 Mol Cell; ESRP1/2 promote 11a inclusion"),
    dict(id="ESRP_CTNND1_ex2", family=["ESRP1", "ESRP2"], gene="ENSG00000198561", symbol="CTNND1", exon=(57789037, 57789155),
         direction=-1, group=("systems", EPI),
         event="CTNND1 exon 2 (119 nt), mesenchymal p120 isoform exon", ref="Warzecha 2009 Mol Cell; ESRPs silence CTNND1 exons 2-3 (epithelial short isoform)"),
    dict(id="ESRP_FGFR2_IIIc", family=["ESRP1", "ESRP2"], gene="ENSG00000066468", symbol="FGFR2", exon=(121517319, 121517463),
         direction=-1, group=("systems", EPI),
         event="FGFR2 exon IIIc (145 nt), mesenchymal", ref="Warzecha 2009 Mol Cell; ESRP1/2 repress IIIc, promote IIIb"),
    dict(id="PTBP1_PTBP2_ex10", family=["PTBP1"], gene="ENSG00000117569", symbol="PTBP2", exon=(96806419, 96806452),
         direction=-1, group=("systems", NEU),
         event="PTBP2 exon 10 (34 nt), skipped (NMD) where PTBP1 is high", ref="Boutz 2007 Genes Dev; Spellman 2007 Mol Cell"),
    dict(id="PTBP1_DLG4_ex18", family=["PTBP1"], gene="ENSG00000132535", symbol="DLG4", exon=(7193483, 7193584),
         direction=-1, group=("systems", NEU),
         event="DLG4 (PSD-95) exon 18 (102 nt), repressed by PTBP1/2", ref="Zheng 2012 Nat Neurosci"),
    dict(id="PTBP1_PBX1_ex7", family=["PTBP1"], gene="ENSG00000185630", symbol="PBX1", exon=(164820072, 164820184),
         direction=-1, group=("systems", NEU),
         event="PBX1 exon 7 (113 nt), Pbx1a neuronal isoform", ref="Linares 2015 eLife"),
    dict(id="RBFOX_MYH10_N30", family=["RBFOX1", "RBFOX2", "RBFOX3"], gene="ENSG00000133026", symbol="MYH10", exon=(8576643, 8576672),
         direction=+1, group=("systems", NEU),
         event="MYH10 (NMHC II-B) N30 exon (30 nt), neural", ref="Kawamoto 2004; Nakahata & Kawamoto 2005 NAR; Underwood 2005 MCB; Fox-3 2009 JBC"),
    dict(id="RBPMS_ACTN1_NM", family=["RBPMS"], gene="ENSG00000072110", symbol="ACTN1", exon=(68878989, 68879069),
         direction=-1, group=("systems", SPL),
         event="ACTN1 non-muscle (NM) mutually exclusive exon (81 nt)", ref="Nakagaki-Silva 2019 eLife; Barnhart 2022 NAR (RBPMS represses ACTN1 NM exon)"),
    dict(id="RBPMS_ACTN1_SM", family=["RBPMS"], gene="ENSG00000072110", symbol="ACTN1", exon=(68878458, 68878523),
         direction=+1, group=("systems", SPL),
         event="ACTN1 smooth-muscle (SM) mutually exclusive exon (66 nt)", ref="Nakagaki-Silva 2019 eLife; Gromak 2003 / Matlin 2007 (PTB represses SM exon)"),
    dict(id="RBPMS_TPM1_ex3NM", family=["RBPMS"], gene="ENSG00000140416", symbol="TPM1", exon=(63044027, 63044152),
         direction=-1, group=("systems", SPL),
         event="TPM1 exon 3 (126 nt), non-smooth-muscle mutually exclusive exon", ref="Nakagaki-Silva 2019 eLife; UniProt RBPMS (represses TPM1 exon 3)"),
    dict(id="RBPMS_TPM1_ex2SM", family=["RBPMS"], gene="ENSG00000140416", symbol="TPM1", exon=(63043706, 63043831),
         direction=+1, group=("systems", SPL),
         event="TPM1 exon 2 (126 nt), smooth-muscle mutually exclusive exon", ref="Nakagaki-Silva 2019 eLife"),
    dict(id="QKI_NUMB_ex12", family=["QKI"], gene="ENSG00000133961", symbol="NUMB", exon=(73279281, 73279424),
         direction=-1, group=("top_z", "QKI", 15),
         event="NUMB exon 12 (144 nt, PRR insert)", ref="Zong 2014 PLoS Genet (QKI-5 represses NUMB exon 12 via SF1 competition)"),
]

UNTESTABLE = [
    ("ESRP1/2 -> FGFR2 exon IIIb (148 nt, chr10:121518682-121518829)", "exon boundaries absent from the long-read site table"),
    ("ESRP1/2 -> CD44 variable exons v2-v10", "all variable-exon boundaries absent from the site table"),
    ("ESRP1/2 -> CTNND1 exon 3 (chr11:57791385-57791673)", "boundaries absent from the site table"),
    ("NOVA1/2 -> GABRG2 exon 9 (24 nt)", "GABRG2 is not among the annotated genes with long-read data"),
    ("NOVA1/2 -> AGRN Z exons (12, 24, 33 nt)", "boundaries absent from the site table"),
    ("NOVA -> APLP2 neural exon (mouse exon 12a)", "the short APLP2 cassette exons are absent or constitutive (usage 0.84-0.90 everywhere)"),
    ("ELAVL3/4 -> NF1 exon 23a (63 nt)", "boundaries absent from the site table"),
    ("SRRM4 -> REST neural exon N", "boundaries absent from the site table"),
    ("PTBP1 / RBFOX -> SRC N1 exon (18 nt)", "boundaries absent from the site table (SRC has 3 sites)"),
    ("MBNL1 -> ATP2A1 exon 22 (42 nt)", "boundaries absent from the site table"),
    ("MBNL1 / CELF1 -> INSR exon 11 (36 nt)", "boundaries absent from the site table"),
    ("CELF1 / MBNL1 -> TNNT2 exon 5 (30 nt)", "constitutive in the embryo (usage 1.00 in every system) and cardiac-restricted gene"),
    ("MBNL1 -> CLCN1 exon 7a", "CLCN1 has no sites in the table"),
    ("MBNL1 -> LDB3 exon 11", "LDB3 median 14 spanning reads per system; no cassette with coverage"),
    ("RBM20 -> TTN PEVK / N2BA exons", "at most ~10 spanning reads per system (somite, splanchnic LPM only)"),
    ("RBM20 -> CAMK2D exon 14 (33 nt)", "boundaries absent from the site table"),
    ("RBPMS -> FLNB exon 30", "FLNB not among the annotated genes with long-read data"),
]


def model_list(chrom):
    """(fold, path) lists: primary (never fitted the chromosome) and secondary (final2, for test/validation only)."""
    if chrom in TEST or chrom in VAL or chrom in FOLDS[0]:
        prim = [(0, R2 / f"runs/film_embed_fold0_seed{s}_v2.pt") for s in range(1, 21)]
        sec = [(-1, R2 / f"runs/film_embed_fold-1_seed{s}_final2.pt") for s in (1, 2, 3)] if chrom in TEST + VAL else []
    else:
        f = [k for k, v in FOLDS.items() if chrom in v][0]
        prim = [(f, R2 / f"runs/film_embed_fold{f}_seed{s}_v2.pt") for s in (1, 2, 3)]
        sec = []
    return prim, sec


class ModelCache:
    def __init__(self, F, sites, X_cond, base, n_ct, n_sys, sys_idx, dev, steps=64):
        self.F, self.sites, self.X, self.base = F, sites, X_cond, base
        self.args = (F.shape[1], X_cond.shape[1], n_ct, n_sys, sys_idx, dev)
        self.dev, self.steps = dev, steps
        self.fs, self.m = {}, {}

    def features(self, fold):
        if fold not in self.fs:
            self.fs[fold] = al.standardized_features(self.F, self.sites, fold)
        return self.fs[fold]

    def get(self, fold, path):
        key = str(path)
        if key not in self.m:
            model = al.load_film(path, *self.args)
            M = al.ig_matrices(model, self.X, self.base, self.dev, steps=self.steps)
            J = al.local_jacobian(model, self.X, self.dev)
            G = al.g_values(model, self.X, self.dev)
            self.m[key] = dict(model=model, M=M, J=J, G=G, fold=fold)
        return self.m[key]

    def site_vectors(self, fold, path, idx):
        return al.site_h(self.get(fold, path)["model"], self.features(fold), np.asarray(idx), self.dev)


def coverage(N_i, train):
    """Cell types with >= 30 spanning reads (the threshold the trainer used to centre deviations); single exons rarely
    reach 150 reads in enough cell types of a group."""
    return N_i >= MIN_MEAN, MIN_MEAN


def rank_abs(v, k):
    return int((np.abs(v) > np.abs(v[k])).sum()) + 1


def rbp_modules(z_train, names, cut=0.5):
    C = np.corrcoef(z_train.T)
    D = np.clip(1 - C, 0, 2); np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=cut, criterion="distance")
    return lab, C


def attribution_for_site(mc, h, covt, G, X, base, n_rbp):
    """Centred IG attribution averaged over G, RBP level; local gradient x input averaged over G; predicted deviations."""
    M, J, Gv = mc["M"], mc["J"], mc["G"]
    A = h @ (M[G].mean(0) - M[covt].mean(0))  # [d_cond]
    LG = np.mean([(h @ J[c]) * (X[c] - base) for c in G], 0)
    D = Gv @ h  # [C] uncentred
    Dc = D - D[covt].mean()
    return al.rbp_level(A, n_rbp), al.rbp_level(LG, n_rbp), Dc


_BG = {}


def background(cache, data, mlist, Gmask, gkey):
    """Base rate for a case: ensemble RBP-level attributions (same models, same group) at alternative sites on the
    chromosomes those models never fitted, covered in >= 2 group cell types, >= 5 other cell types, >= 3 training ones."""
    fold = mlist[0][0]; key = (fold, len(mlist), gkey)
    if key in _BG:
        return _BG[key]
    sites, R, N, train, X, base, names = (data[k] for k in ("sites", "R", "N", "train", "X", "base", "names"))
    chroms = TEST + VAL + FOLDS[0] if fold == 0 else (TEST if fold == -1 else FOLDS[fold])
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    cov = N >= MIN_MEAN; covt = cov & train[None]
    ok = (np.isin(sites.chrom.values, chroms) & (pooled >= EPS) & (pooled <= 1 - EPS) & ((cov & Gmask[None]).sum(1) >= 2)
          & ((cov & ~Gmask[None]).sum(1) >= 5) & (covt.sum(1) >= 3))
    idx = np.nonzero(ok)[0]; nr = len(names); dev = cache.dev
    G = torch.as_tensor(Gmask & train, device=dev); cv = torch.as_tensor(covt[idx].astype(np.float32), device=dev)
    acc = np.zeros((len(idx), nr))
    for f, path in mlist:
        mc = cache.get(f, path)
        M = torch.as_tensor(mc["M"], device=dev, dtype=torch.float32); Mf = M.reshape(M.shape[0], -1); MG = M[G].mean(0)
        H = torch.as_tensor(cache.site_vectors(f, path, idx), device=dev, dtype=torch.float32)
        for s0 in range(0, len(idx), 2000):
            c_ = cv[s0:s0 + 2000]; Mc = (c_ @ Mf / c_.sum(1, keepdim=True)).reshape(len(c_), 33, -1)
            a = torch.einsum("bk,bkd->bd", H[s0:s0 + 2000], MG[None] - Mc)
            acc[s0:s0 + len(c_)] += (a[:, :nr] + a[:, nr:]).double().cpu().numpy() / len(mlist)
    ranks = np.argsort(np.argsort(-np.abs(acc), 1), 1) + 1
    _BG[key] = (idx, acc, ranks)
    return _BG[key]


def analyse_site(i, cfg, data, cache, models, label_mod, n_mod):
    sites, ct, R, N, L, X, base, zct, names, train = (data[k] for k in ("sites", "ct", "R", "N", "L", "X", "base", "zct", "names", "train"))
    n_rbp = len(names)
    cov, thr = coverage(N[i], train)
    covt = cov & train
    obs = L[i] - L[i][covt].mean()
    systems = ct.system.values
    if cfg["group"][0] == "systems":
        Gmask = np.isin(systems, cfg["group"][1])
    else:  # top-k training cell types by the regulator's z
        k = names.index(cfg["group"][1]); order = np.argsort(-np.where(train, zct[:, k], -np.inf))
        Gmask = np.zeros(len(ct), bool); Gmask[order[:cfg["group"][2]]] = True
    G = np.nonzero(Gmask & train)[0]
    fam = cfg["family"]; fidx = [names.index(r) for r in fam]
    zbar = {r: float(zct[G, names.index(r)].mean()) for r in fam}
    E = {r: int(cfg["direction"] * np.sign(zbar[r])) for r in fam}
    E0 = E[fam[0]]  # family members move the same way in every group used here
    # (a) data switch
    gin, gout = np.nonzero(cov & Gmask)[0], np.nonzero(cov & ~Gmask)[0]
    res = dict(case=cfg["id"], site_index=int(i), chrom=sites.chrom.values[i], strand=sites.strand.values[i],
               type=sites.type.values[i], pos=int(sites.pos.values[i]), split=sites.split.values[i],
               coverage_threshold=int(thr), covered_cell_types=int(cov.sum()), covered_training_cell_types=int(covt.sum()),
               group_training_cell_types=[ct.cell_type.values[c] for c in G], group_covered=int(len(gin)),
               regulator_mean_z_in_group=zbar, expected_sign=E, expected_sign_of_group_deviation=int(E0))
    with np.errstate(all="ignore"):
        Rg, Ng = R[i][gin].sum(), N[i][gin].sum(); Ro, No = R[i][gout].sum(), N[i][gout].sum()
    res["pooled_usage_group"] = float(Rg / max(Ng, 1)); res["pooled_usage_others"] = float(Ro / max(No, 1))
    res["reads_group"] = int(Ng); res["reads_others"] = int(No)
    if len(gin) >= 2 and len(gout) >= 5:
        eff = float(obs[gin].mean() - obs[gout].mean())
        p = float(mannwhitneyu(obs[gin], obs[gout], alternative="greater" if E0 > 0 else "less").pvalue)
    else:
        eff, p = None, None
    res["observed_effect_logit"] = eff; res["observed_effect_p"] = p
    res["covered_cell_types_150"] = int((N[i] >= MIN_EVAL).sum()); res["group_covered_150"] = int(((N[i] >= MIN_EVAL) & Gmask).sum())
    if covt.sum() < 3:
        res["status"] = "insufficient reads (fewer than 3 covered training cell types)"
        return res
    res["data_switch"] = bool(eff is not None and E0 * eff > 0 and p < 0.05)
    # data association baseline over covered training cell types
    ct_idx = np.nonzero(covt)[0]
    with np.errstate(all="ignore"):
        r_all = np.array([np.corrcoef(obs[ct_idx], zct[ct_idx, k])[0, 1] if zct[ct_idx, k].std() > 0 else 0.0 for k in range(n_rbp)])
    r_all = np.nan_to_num(r_all)
    res["data_association"] = {r: dict(r=float(r_all[names.index(r)]), rank_abs=rank_abs(r_all, names.index(r)),
                                       sign_ok=bool(np.sign(r_all[names.index(r)]) == cfg["direction"])) for r in fam}
    res["data_association_top10"] = [(names[k], round(float(r_all[k]), 3)) for k in np.argsort(-np.abs(r_all))[:10]]
    # (b) + (c) per model set
    for setname, mlist in (("primary", models[0]), ("secondary", models[1])):
        if not mlist:
            continue
        As, LGs, Dcs = [], [], []
        for fold, path in mlist:
            mc = cache.get(fold, path)
            h = cache.site_vectors(fold, path, [i])[0]
            A, LG, Dc = attribution_for_site(mc, h, covt, G, X, base, n_rbp)
            As.append(A); LGs.append(LG); Dcs.append(Dc)
        As, LGs, Dcs = np.array(As), np.array(LGs), np.array(Dcs)
        Dm = Dcs.mean(0); Am = As.mean(0); LGm = LGs.mean(0)
        cidx = np.nonzero(cov)[0]
        r, rp = pearsonr(obs[cidx], Dm[cidx]) if len(cidx) > 3 else (np.nan, np.nan)
        per_seed_r = [float(pearsonr(obs[cidx], d[cidx])[0]) for d in Dcs] if len(cidx) > 3 else []
        peff = float(Dm[gin].mean() - Dm[gout].mean()) if len(gin) and len(gout) else None
        s = dict(models=[f"fold{f}/{Path(p).name}" for f, p in mlist], n_seeds=len(mlist),
                 pred_obs_corr=float(r), pred_obs_corr_p=float(rp), per_seed_corr=per_seed_r,
                 predicted_effect_logit=peff, predicted_mean_dev_in_group=float(Dm[G].mean()),
                 completeness_check=dict(sum_attribution=float(Am.sum()), centred_prediction_in_group=float(Dm[G].mean())))
        s["model_predicts"] = bool(peff is not None and E0 * peff > 0 and r > 0 and rp < 0.05)
        reg = {}
        for rname, k in zip(fam, fidx):
            ranks = [rank_abs(a, k) for a in As]
            signs = [bool(np.sign(a[k]) == E[rname]) for a in As]
            reg[rname] = dict(value=float(Am[k]), rank_abs=rank_abs(Am, k),
                              rank_signed=int((E[rname] * Am > E[rname] * Am[k]).sum()) + 1,
                              sign_ok=bool(np.sign(Am[k]) == E[rname]), per_seed_rank_abs=ranks,
                              per_seed_sign_ok_fraction=float(np.mean(signs)),
                              local_gradxinput_rank_abs=rank_abs(LGm, k),
                              local_gradxinput_sign_ok=bool(np.sign(LGm[k]) == E[rname]))
        s["regulators"] = reg
        if setname == "primary":  # base rate for the same models and group
            bidx, bA, bR = background(cache, data, mlist, Gmask, str(cfg["group"]))
            s["background_n_sites"] = int(len(bidx))
            for rname, k in zip(fam, fidx):
                sv = E[rname] * bA[:, k]
                reg[rname]["background_percentile_signed"] = float(np.mean(sv < E[rname] * Am[k]))
                reg[rname]["background_top10_rate"] = float(np.mean(bR[:, k] <= 10))
                reg[rname]["background_median_rank"] = float(np.median(bR[:, k]))
                reg[rname]["background_fraction_rank_better_or_equal"] = float(np.mean(bR[:, k] <= reg[rname]["rank_abs"]))
                reg[rname]["specific"] = bool(reg[rname]["background_percentile_signed"] >= 0.95)
        best = min(fam, key=lambda rn: (not reg[rn]["sign_ok"], reg[rn]["rank_abs"]))
        b = reg[best]
        s["best_family_member"] = best
        s["rbp_named"] = bool(b["rank_abs"] <= 10 and b["sign_ok"] and b["per_seed_sign_ok_fraction"] >= 0.8)
        s["top10_attribution"] = [(names[k], round(float(Am[k]), 4)) for k in np.argsort(-np.abs(Am))[:10]]
        s["top10_local_gradxinput"] = [(names[k], round(float(LGm[k]), 4)) for k in np.argsort(-np.abs(LGm))[:10]]
        if len(As) >= 2:
            pw = [spearmanr(As[a], As[b_])[0] for a in range(len(As)) for b_ in range(a + 1, len(As))]
            s["seed_pairwise_spearman_mean"] = float(np.mean(pw))
        if len(As) >= 6:
            hlf = len(As) // 2
            s["half_ensemble_spearman"] = float(spearmanr(As[:hlf].mean(0), As[hlf:].mean(0))[0])
            s["regulator_rank_half1"] = {rn: rank_abs(As[:hlf].mean(0), k) for rn, k in zip(fam, fidx)}
            s["regulator_rank_half2"] = {rn: rank_abs(As[hlf:].mean(0), k) for rn, k in zip(fam, fidx)}
        # module level
        modA = np.array([[a[label_mod == m].sum() for m in range(1, n_mod + 1)] for a in As])  # [seeds, modules]
        modm = modA.mean(0)
        mods = {}
        for rname, k in zip(fam, fidx):
            m = label_mod[k] - 1
            mods[rname] = dict(module=int(m + 1), module_size=int((label_mod == m + 1).sum()),
                               module_members=[names[j] for j in np.nonzero(label_mod == m + 1)[0]][:25],
                               value=float(modm[m]), rank_abs=rank_abs(modm, m), n_modules=int(n_mod),
                               sign_ok=bool(np.sign(modm[m]) == E[rname]),
                               per_seed_sign_ok_fraction=float(np.mean(np.sign(modA[:, m]) == E[rname])),
                               per_seed_rank_abs=[rank_abs(x, m) for x in modA])
        s["modules"] = mods
        bm = min(fam, key=lambda rn: (not mods[rn]["sign_ok"], mods[rn]["rank_abs"]))
        s["module_named"] = bool(mods[bm]["rank_abs"] <= 3 and mods[bm]["sign_ok"] and mods[bm]["per_seed_sign_ok_fraction"] >= 0.8)
        top_mod = np.argsort(-np.abs(modm))[:5]
        s["top5_modules"] = [dict(module=int(m + 1), value=round(float(modm[m]), 4), size=int((label_mod == m + 1).sum()),
                                  members=[names[j] for j in np.nonzero(label_mod == m + 1)[0]][:12]) for m in top_mod]
        res[setname] = s
        if setname == "primary":
            res["_celltype_table"] = pd.DataFrame(dict(cell_type=ct.cell_type.values, system=systems, train=train,
                                                       in_group=Gmask, reads_using=R[i], reads_spanning=N[i],
                                                       usage=R[i] / np.maximum(N[i], 1), covered=cov,
                                                       observed_centred_logit=np.where(cov, obs, np.nan),
                                                       predicted_centred_logit=Dm))
    return res


def setup(dev):
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values.astype(bool)
    L = logit_u(R, N)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = list(e["rbp_names"]); zct = e["z"][:len(ct)].astype(np.float64)
    base = X_cond[train].mean(0, keepdims=True)
    cache = ModelCache(F, sites, X_cond, base, len(ct), n_sys, sys_idx, dev)
    label_mod, C = rbp_modules(zct[train], names)
    data = dict(sites=sites, ct=ct, R=R, N=N, L=L, X=X_cond.astype(np.float64), base=base[0].astype(np.float64),
                zct=zct, names=names, train=train, C=C)
    return data, cache, label_mod, int(label_mod.max())


def find_site(sites, gene, exon):
    S = sites[sites.gene == gene]
    strand = S.strand.values[0]
    pos = exon[0] if strand == "+" else exon[1]
    m = S[(S.type == "acceptor") & (S.pos == pos)]
    assert len(m) == 1, (gene, exon, len(m))
    return int(m.index[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    OUT.mkdir(parents=True, exist_ok=True)
    data, cache, label_mod, n_mod = setup(dev)
    names = data["names"]
    mod_json = {int(m): [names[j] for j in np.nonzero(label_mod == m)[0]] for m in range(1, n_mod + 1)}
    (OUT / "modules.json").write_text(json.dumps(dict(cut="1 - Pearson r = 0.5, average linkage, RBP z over training cell types",
                                                      n_modules=n_mod, modules=mod_json), indent=1))
    print(f"{n_mod} modules; sizes of the largest: {sorted([len(v) for v in mod_json.values()])[-8:]}", flush=True)
    for r in ("ESRP1", "ESRP2", "PTBP1", "RBFOX1", "RBFOX3", "RBPMS", "QKI", "SRRM4", "NOVA1", "NOVA2"):
        k = names.index(r); m = label_mod[k]
        partners = int((data["C"][k] >= 0.8).sum() - 1)
        print(f"  {r}: module {m} (size {(label_mod == m).sum()}), RBPs with r >= 0.8: {partners}", flush=True)
    results, rows = [], []
    for cfg in CASES:
        i = find_site(data["sites"], cfg["gene"], cfg["exon"])
        res = analyse_site(i, cfg, data, cache, model_list(data["sites"].chrom.values[i]), label_mod, n_mod)
        res.update(event=cfg["event"], reference=cfg["ref"], regulators=cfg["family"], direction=cfg["direction"], gene=cfg["symbol"])
        if "status" in res:
            results.append(res); rows.append(dict(case=cfg["id"], chrom=res["chrom"], status=res["status"], covered=res["covered_cell_types"]))
            print(json.dumps(rows[-1]), flush=True)
            continue
        tab = res.pop("_celltype_table"); tab.to_csv(OUT / f"celltypes_{cfg['id']}.tsv", sep="\t", index=False, float_format="%.4f")
        results.append(res)
        p = res["primary"]; best = p["best_family_member"]; b = p["regulators"][best]; mb = p["modules"][best]
        row = dict(case=cfg["id"], chrom=res["chrom"], seeds=p["n_seeds"], covered=res["covered_cell_types"], thr=res["coverage_threshold"],
                   group_covered=res["group_covered"], usage_group=round(res["pooled_usage_group"], 3), usage_others=round(res["pooled_usage_others"], 3),
                   expected_sign=res["expected_sign_of_group_deviation"],
                   obs_effect=None if res["observed_effect_logit"] is None else round(res["observed_effect_logit"], 3),
                   obs_p=None if res["observed_effect_p"] is None else float(f"{res['observed_effect_p']:.2g}"), data_switch=res["data_switch"],
                   pred_corr=round(p["pred_obs_corr"], 3), pred_effect=None if p["predicted_effect_logit"] is None else round(p["predicted_effect_logit"], 3),
                   model_predicts=p["model_predicts"], best_regulator=best, rank=b["rank_abs"], sign_ok=b["sign_ok"],
                   seed_sign_ok=round(b["per_seed_sign_ok_fraction"], 2), seed_ranks=",".join(map(str, b["per_seed_rank_abs"][:20])),
                   rbp_named=p["rbp_named"], module_rank=f"{mb['rank_abs']}/{mb['n_modules']}", module_size=mb["module_size"],
                   module_sign_ok=mb["sign_ok"], module_named=p["module_named"],
                   seed_spearman=round(p.get("seed_pairwise_spearman_mean", np.nan), 3),
                   data_assoc_rank=res["data_association"][best]["rank_abs"], data_assoc_r=round(res["data_association"][best]["r"], 3),
                   gradxinput_rank=b["local_gradxinput_rank_abs"],
                   final2_rank=res["secondary"]["regulators"][best]["rank_abs"] if "secondary" in res else None,
                   final2_sign_ok=res["secondary"]["regulators"][best]["sign_ok"] if "secondary" in res else None,
                   bg_sites=p["background_n_sites"], bg_top10_rate=round(b["background_top10_rate"], 3),
                   bg_percentile_signed=round(b["background_percentile_signed"], 3), specific=b["specific"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "cases.json").write_text(json.dumps(dict(cases=results, untestable=[dict(pair=a, reason=b) for a, b in UNTESTABLE]), indent=1))
    pd.DataFrame(rows).to_csv(OUT / "cases_summary.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
