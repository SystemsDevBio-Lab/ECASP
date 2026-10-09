#!/usr/bin/env python3
"""Non-RBP control condition vectors: does the identity of the 356 RBPs in the condition vector matter?

Builds condition files with exactly the layout and conventions of round2_rbp.py (log1p CPM of pseudobulk counts per
cell type and per developmental system; each gene standardized with mean and SD over the 117 training cell types only;
zero SD -> 1), from round2/condition/gene_expression.npz (same pseudobulk; verified identical to rbp_expression.npz for
the 345 RBPs it contains).

Candidate genes: genes of gene_expression.npz that are not among the 356 RBPs and not, best effort, any other RNA-binding
or splicing gene: union of the RBP lists in OpenSpliceAI/data (all_RBP_genes, 20260225_RBP_name, 20260225_RBP_name2,
final_RBP_gene_names), the factors of the RBP motif catalog, and gene-name prefixes of RNA-binding / splicing families
(HNRNP, SRSF, RBM, CELF, ELAVL, MBNL, NOVA, RBFOX, PTBP, SNRP, SF3, PRPF, DDX, DHX, LSM, U2AF, ... and ribosomal
proteins). Names from the GENCODE v32 GTF used by round2_rbp.py.

Panels (356 genes each):
  matched1-3  bin-matched to the RBP panel on mean log CPM and SD over training cell types (10 mean bins x 5 SD bins,
              edges at RBP-panel quantiles; the three panels are disjoint; nearest unused candidate when a bin runs out)
  topvar      the 356 candidates with the largest SD of log CPM over training cell types
  random      356 candidates drawn uniformly, no matching
Output: round2/condition/ctrl_<panel>.npz (rbp_names, rbp_ids, conditions, log_cpm, z, held_out, train) and
round2/explain/nonrbp_control/panels.json (matching quality, effective dimension, gene lists).
Usage: python explain_nonrbp_build.py
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/nonrbp_control"
GTF = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"
LISTS = Path("/home2/xyf/project/OpenSpliceAI/data")
CATALOG = Path("/home2/xyf/project/Fabric_Alphagenome/data/processed/rbp_motif_catalog/motif_catalog.tsv")
PREFIXES = ["HNRNP", "HNRPLL", "SRSF", "RBM", "CELF", "ELAVL", "MBNL", "NOVA", "RBFOX", "PTBP", "SNRP", "SNRNP", "SF1",
            "SF3", "SFPQ", "SFSWAP", "PRPF", "DDX", "DHX", "LSM", "U2AF", "U2SURP", "KHDRB", "KHSRP", "QKI", "ESRP",
            "TRA2", "CLK", "SRPK", "SRRM", "SNU13", "SART", "PUF60", "TIA1", "TIAL1", "PCBP", "ZC3H", "ZCCHC", "ZFR",
            "CPSF", "CSTF", "NUDT21", "CPEB", "PABP", "IGF2BP", "LIN28", "MSI1", "MSI2", "YTHD", "METTL", "EIF4", "EIF3",
            "RNPS1", "SNW1", "CWC", "CDC5L", "PLRG1", "BUD13", "BUD31", "ISY1", "AQR", "XAB2", "SYF2", "CRNKL1", "PPIL",
            "SON", "ACIN1", "PNN", "SAP18", "SAP30BP", "MAGOH", "EIF4A3", "CASC3", "THOC", "ALYREF", "NXF", "UPF", "SMG",
            "STAU", "FUS", "EWSR1", "TAF15", "TARDBP", "MATR3", "RALY", "SYNCRIP", "NONO", "PSPC1", "A1CF", "APOBEC",
            "ADAR", "DAZ", "BOLL", "PUM", "NANOS", "CIRBP", "RBMS", "RBPMS", "LUC7L", "SUGP", "GPATCH", "CHERP", "SNIP1",
            "SMN", "GEMIN", "DDX", "EXOSC", "DIS3", "XRN", "ZNF638", "RNF113", "SLU7", "PRPF", "TXNL4", "USP39", "SNRNP",
            "HTATSF1", "SUPT6H", "SRSF", "SCAF", "SREK1", "RSRC", "RBBP6", "PPWD1", "WBP4", "WBP11", "TFIP11", "NCBP",
            "SNUPN", "PHAX", "SMNDC1", "FRG1", "RBMX", "SRSF", "TRNAU1AP", "LARP", "SSB", "CNOT", "PAIP", "YBX",
            "RPL", "RPS", "MRPL", "MRPS", "RPLP", "FXR", "FMR1", "NOL", "NOP", "FBL", "DKC1", "GAR1", "NHP2", "NOP10",
            "MKI67IP", "NCL", "NPM1", "HNRNPU", "SAFB", "CELF", "ZRANB2", "RBFOX", "ESRP", "QKI", "CPEB", "CSDE1",
            "UNK", "ZNF326", "SAMD4", "CAPRIN", "G3BP", "TDRD", "PIWIL", "AGO", "DICER", "DROSHA", "DGCR8", "TNRC6",
            "MOV10", "ZC3HAV1", "HELZ", "SKIV2L", "MTREX", "ZCCHC", "PARN", "PAN2", "PAN3", "DCP", "EDC", "PATL",
            "ROQUIN", "RC3H", "ZFP36", "TTP", "AUH", "HuR"]
EXACT = {"SON", "FUS", "NCL", "SSB", "UNK", "AQR", "SMN1", "SMN2", "SF1", "U2AF1", "U2AF2", "PNN", "ACIN1", "TIA1",
         "QKI", "NONO", "SFPQ", "MATR3", "RALY", "SYNCRIP", "SAFB", "SAFB2", "PTBP1", "PTBP2", "PTBP3"}
N_PANEL, SEED = 356, 20261009


def gtf_genes():
    name, gtype = {}, {}
    with open(GTF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            gid = p[8].split('gene_id "', 1)[1].split('"', 1)[0]
            name[gid] = p[8].split('gene_name "', 1)[1].split('"', 1)[0]
            gtype[gid] = p[8].split('gene_type "', 1)[1].split('"', 1)[0]
    return name, gtype


def rbp_like_names():
    names, ids = set(), set()
    for f in ["all_RBP_genes.txt", "20260225_RBP_name.txt", "20260225_RBP_name2.txt", "final_RBP_gene_names.txt",
              "all_RBP_gene_names.txt"]:
        for line in open(LISTS / f):
            for tok in re.findall(r'[A-Za-z0-9_.\-]+', line):
                (ids if tok.startswith("ENSG") else names).add(tok)
    import pandas as pd
    cat = pd.read_csv(CATALOG, sep="\t")
    for col, dest in (("factor_gene_names", names), ("factor_gene_ids", ids)):
        for v in cat[col].dropna():
            for tok in json.loads(v):
                dest.add(tok)
    return names, ids


def is_rbp_like(nm, names):
    if nm in names or nm in EXACT:
        return True
    return any(nm.startswith(p) for p in PREFIXES if p not in EXACT)


def summary_stats(z_train):
    sv = np.linalg.svd(z_train - z_train.mean(0), compute_uv=False) ** 2
    frac = np.cumsum(sv) / sv.sum()
    return dict(components_for_90pct_variance=int(np.searchsorted(frac, 0.9) + 1),
                participation_ratio=float(sv.sum() ** 2 / (sv ** 2).sum()),
                top1_variance_fraction=float(frac[0]), top5_variance_fraction=float(frac[4]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    g = np.load(R2 / "condition/gene_expression.npz", allow_pickle=True)
    assert (e["conditions"] == g["conditions"]).all()
    train, held = e["train"], e["held_out"]
    # reproduce the RBP z exactly (sanity check of the conventions)
    lc_r = e["log_cpm"].astype(np.float64)
    mu, sd = lc_r[train].mean(0), lc_r[train].std(0); sd[sd == 0] = 1.0
    zr = ((lc_r - mu) / sd).astype(np.float32)
    z_err = float(np.abs(zr - e["z"]).max())
    name, gtype = gtf_genes()
    rnames, rids = rbp_like_names()
    genes = g["genes"]; lc = g["log_cpm"].astype(np.float64)
    rbp_ids = set(e["rbp_ids"])
    excl_reason = {"rbp_panel": 0, "rbp_like": 0, "no_name": 0}
    cand = []
    for k, gid in enumerate(genes):
        if gid in rbp_ids:
            excl_reason["rbp_panel"] += 1; continue
        nm = name.get(gid)
        if nm is None:
            excl_reason["no_name"] += 1; continue
        if gid in rids or is_rbp_like(nm, rnames):
            excl_reason["rbp_like"] += 1; continue
        cand.append(k)
    cand = np.array(cand)
    m_c, s_c = lc[train][:, cand].mean(0), lc[train][:, cand].std(0)
    m_r, s_r = lc_r[train].mean(0), lc_r[train].std(0)
    keep = s_c > 0  # constant genes cannot be standardized meaningfully
    cand, m_c, s_c = cand[keep], m_c[keep], s_c[keep]
    print(f"candidates {len(cand)} (excluded: {excl_reason}, constant {int((~keep).sum())}); RBP z reproduced to {z_err:.2e}")

    # bin matching on RBP-panel quantiles
    rng = np.random.default_rng(SEED)
    me = np.quantile(m_r, np.linspace(0, 1, 11)); me[0], me[-1] = -np.inf, np.inf
    se = np.quantile(s_r, np.linspace(0, 1, 6)); se[0], se[-1] = -np.inf, np.inf
    bin_r = (np.searchsorted(me, m_r, side="right") - 1) * 5 + (np.searchsorted(se, s_r, side="right") - 1)
    bin_c = (np.searchsorted(me, m_c, side="right") - 1) * 5 + (np.searchsorted(se, s_c, side="right") - 1)
    zs = lambda m, s: np.stack([(m - m_r.mean()) / m_r.std(), (s - s_r.mean()) / s_r.std()], 1)  # noqa: E731
    Pc, Pr = zs(m_c, s_c), zs(m_r, s_r)
    used = np.zeros(len(cand), bool)
    panels, fallback = {}, {}
    for p in (1, 2, 3):
        sel, fb = [], 0
        for b in np.unique(bin_r):
            need = np.nonzero(bin_r == b)[0]
            pool = np.nonzero((bin_c == b) & ~used)[0]
            take = rng.choice(pool, min(len(need), len(pool)), replace=False) if len(pool) else np.array([], int)
            used[take] = True; sel += list(take)
            for j in need[len(take):]:  # nearest unused candidate to that RBP
                d = ((Pc - Pr[j]) ** 2).sum(1); d[used] = np.inf
                t = int(np.argmin(d)); used[t] = True; sel.append(t); fb += 1
        panels[f"matched{p}"] = np.array(sel); fallback[f"matched{p}"] = fb
    panels["topvar"] = np.argsort(-s_c)[:N_PANEL]
    panels["random"] = np.random.default_rng(SEED + 7).choice(len(cand), N_PANEL, replace=False)

    report = {"candidates": int(len(cand)), "excluded": excl_reason, "rbp_z_reproduction_max_abs_error": z_err,
              "rbp_panel": dict(mean_logcpm_median=float(np.median(m_r)), sd_median=float(np.median(s_r)), **summary_stats(e["z"][train].astype(np.float64))),
              "panels": {}}
    nr = len(rbp_ids)
    for p, sel in panels.items():
        assert len(sel) == N_PANEL == nr and len(set(sel)) == N_PANEL
        cols = cand[sel]
        L = lc[:, cols]
        mu_, sd_ = L[train].mean(0), L[train].std(0); sd_[sd_ == 0] = 1.0
        z = ((L - mu_) / sd_).astype(np.float32)
        ids = genes[cols]; names = np.array([name[i] for i in ids])
        np.savez_compressed(R2 / "condition" / f"ctrl_{p}.npz", rbp_names=names, rbp_ids=ids, conditions=e["conditions"],
                            log_cpm=L.astype(np.float32), z=z, held_out=held, train=train)
        mm, ss = L[train].mean(0), L[train].std(0)
        report["panels"][p] = dict(
            fallback_nearest=fallback.get(p), mean_logcpm_median=float(np.median(mm)), sd_median=float(np.median(ss)),
            ks_mean_vs_rbp=dict(stat=float(ks_2samp(mm, m_r).statistic), p=float(ks_2samp(mm, m_r).pvalue)),
            ks_sd_vs_rbp=dict(stat=float(ks_2samp(ss, s_r).statistic), p=float(ks_2samp(ss, s_r).pvalue)),
            protein_coding=int(sum(gtype[i] == "protein_coding" for i in ids)),
            **summary_stats(z[train].astype(np.float64)), genes=list(names))
        r = report["panels"][p]
        print(f"{p:9s} median mean {r['mean_logcpm_median']:.2f} sd {r['sd_median']:.2f} | KS mean {r['ks_mean_vs_rbp']['stat']:.3f} "
              f"(p {r['ks_mean_vs_rbp']['p']:.2g}) KS sd {r['ks_sd_vs_rbp']['stat']:.3f} (p {r['ks_sd_vs_rbp']['p']:.2g}) | "
              f"90% var comps {r['components_for_90pct_variance']} PR {r['participation_ratio']:.2f} | fallback {r['fallback_nearest']}")
    rp = report["rbp_panel"]
    print(f"rbp       median mean {rp['mean_logcpm_median']:.2f} sd {rp['sd_median']:.2f} | 90% var comps {rp['components_for_90pct_variance']} PR {rp['participation_ratio']:.2f}")
    ov = {f"{a}-{b}": len(set(panels[a]) & set(panels[b])) for a in panels for b in panels if a < b}
    report["overlap_between_panels"] = ov; print("overlaps", ov)
    (OUT / "panels.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
