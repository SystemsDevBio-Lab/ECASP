#!/usr/bin/env python3
"""Host-gene expression per condition (short-read pseudobulk log CPM) for all genes of the round-2 sites, and its
deviation from the mean over training cell types. Output: round2/condition/gene_expression.npz (genes, log_cpm
[conditions, genes], conditions). Usage: python round2_gene_expr.py"""
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
SR = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/gene_matrix_Illumina.h5ad"
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t"); genes = sorted(set(sites.gene))
ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
a = ad.read_h5ad(SR); X = sp.csr_matrix(a.X); total = np.asarray(X.sum(1)).ravel()
present = [g for g in genes if g in a.var_names]; print("genes", len(genes), "in short-read matrix", len(present))
conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
ci = {c: i for i, c in enumerate(ct.cell_type)}; rows, cols = [], []
for j, c in enumerate(a.obs.cell_type.astype(str).values):
    if c in ci: rows.append(ci[c]); cols.append(j)
for j, s in enumerate(a.obs.developmental_system.astype(str).values):
    if s in SYSTEMS: rows.append(len(ct) + SYSTEMS.index(s)); cols.append(j)
K = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(conds), X.shape[0]))
cnt = np.asarray((K @ X[:, a.var_names.get_indexer(present)]).todense()); lib = K @ total
np.savez_compressed(BASE / "round2/condition/gene_expression.npz", genes=np.array(present), conditions=np.array(conds),
                    log_cpm=np.log1p(cnt / lib[:, None] * 1e6).astype(np.float32))
print("saved")
