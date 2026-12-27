#!/usr/bin/env python3
"""Condition vectors with the paper's input genes, for the system-scale model.

Genes: the 753 features of the published ECASP condition vector (data/tissue_expression_features_scaled.csv: 344 RBPs
of data/final_RBP_gene_names.txt and 409 developmental-system marker genes), plus NOVA2 and SON (not in the published
set; NOVA1 already is). Symbols are mapped to Ensembl IDs with the GENCODE v32 GTF used by round2_rbp.py.
Expression: short-read counts summed over the cells of each condition (145 cell types, then the 15 systems), scaled to
counts per million of that condition's total counts, then log1p (as round2_rbp.py). The trainer standardizes these
values over its own training samples, so a held-out system never contributes to the scaling.

Output: round2/condition/paper755.npz with rbp_names (gene symbols, kept under this key so the trainers can read the
file like rbp_expression.npz), rbp_ids, is_rbp, conditions, log_cpm [160, genes], z (standardized over training cell
types, for compatibility), held_out, train; and paper755_summary.json (genes not found).
Usage: python sysscale_condition.py
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[2]
BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
OUT = BASE / "round2/condition"
SR = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/gene_matrix_Illumina.h5ad"
GTF = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]


def symbol_to_id():
    m = {}
    with open(GTF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "gene":
                continue
            gid = p[8].split('gene_id "', 1)[1].split('"', 1)[0]
            name = p[8].split('gene_name "', 1)[1].split('"', 1)[0]
            m.setdefault(name, gid)
    return m


def main():
    feats = list(pd.read_csv(REPO / "data/tissue_expression_features_scaled.csv", index_col=0).columns)
    rbps = set(l.strip() for l in open(REPO / "data/final_RBP_gene_names.txt") if l.strip())
    genes = feats + [g for g in ("NOVA2", "SON") if g not in feats]
    s2i = symbol_to_id()
    a = ad.read_h5ad(SR)
    vn = pd.Index(a.var_names)
    sym = a.var[a.var.columns[0]].astype(str) if len(a.var.columns) else None
    keep, ids, missing = [], [], []
    for g in genes:
        gid = s2i.get(g)
        if gid is not None and gid in vn:
            keep.append(g); ids.append(gid)
        elif g in vn:
            keep.append(g); ids.append(g)
        else:
            missing.append(g)
    X = sp.csr_matrix(a.X); total = np.asarray(X.sum(1)).ravel()
    Xg = X[:, vn.get_indexer(ids)]
    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
    conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
    ci = {c: i for i, c in enumerate(ct.cell_type)}; rows, cols = [], []
    for j, c in enumerate(a.obs.cell_type.astype(str).values):
        if c in ci:
            rows.append(ci[c]); cols.append(j)
    for j, s in enumerate(a.obs.developmental_system.astype(str).values):
        if s in SYSTEMS:
            rows.append(len(ct) + SYSTEMS.index(s)); cols.append(j)
    K = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(conds), X.shape[0]))
    counts = np.asarray((K @ Xg).todense(), np.float64); lib = K @ total
    log_cpm = np.log1p(counts / lib[:, None] * 1e6)
    train = np.zeros(len(conds), bool); train[:len(ct)] = ~ct.held_out.values
    mu, sd = log_cpm[train].mean(0), log_cpm[train].std(0); sd[sd == 0] = 1.0
    held = np.zeros(len(conds), bool); held[:len(ct)] = ct.held_out.values
    np.savez_compressed(OUT / "paper755.npz", rbp_names=np.array(keep), rbp_ids=np.array(ids), is_rbp=np.array([g in rbps or g in ("NOVA2", "SON") for g in keep]),
                        conditions=np.array(conds), log_cpm=log_cpm.astype(np.float32), z=((log_cpm - mu) / sd).astype(np.float32),
                        held_out=held, train=train)
    # agreement with the published scaled features on the systems (same genes)
    pub = pd.read_csv(REPO / "data/tissue_expression_features_scaled.csv", index_col=0)
    sysrows = log_cpm[len(ct):]; zs = (sysrows - sysrows.mean(0)) / (sysrows.std(0) + 1e-9)
    common = [g for g in keep if g in pub.columns]
    r = [np.corrcoef(zs[:, keep.index(g)], pub.loc[SYSTEMS, g].values)[0, 1] for g in common]
    summ = dict(genes_requested=len(genes), genes_kept=len(keep), missing=missing, rbps_kept=int(sum(g in rbps for g in keep)),
                median_corr_with_published_system_features=float(np.nanmedian(r)), q10_corr=float(np.nanquantile(r, 0.1)))
    (OUT / "paper755_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
