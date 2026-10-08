#!/usr/bin/env python3
"""Round 2 condition vectors (ECASP_IMPROVEMENT_PLAN_zh.md, item 12): RBP expression per cell type and per system.

RBPs: the 344 of the original condition vector (data/final_RBP_gene_names.txt) plus 12 neural and muscle
splicing regulators requested by the user (NOVA2, SON, RBM20, MBNL2, PTBP2, CELF4, SRRM4, ELAVL2-4, CELF2, RBPMS), mapped to Ensembl
IDs with GENCODE v32 gene names. Expression: short-read counts summed over the cells of each condition, scaled to
counts per million of that condition's total counts, then log1p. Each RBP is standardized with the mean and standard
deviation over the training cell types only; the same transform is applied to held-out cell types and to systems.

Output (round2/condition/): rbp_expression.npz with rbp_names, rbp_ids, conditions (cell types, then "system:<name>"),
log_cpm, z, held_out; and summary.json with the effective dimension of the training-type matrix.
Usage: python round2_rbp.py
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
    OUT.mkdir(parents=True, exist_ok=True)
    EXTRA = ["NOVA2", "SON", "RBM20", "MBNL2", "PTBP2", "CELF4", "SRRM4", "ELAVL2", "ELAVL3", "ELAVL4", "CELF2", "RBPMS"]
    base = [l.strip() for l in open(REPO / "data/final_RBP_gene_names.txt") if l.strip()]
    rbp = base + [g for g in EXTRA if g not in base]
    s2i = symbol_to_id()
    missing = [g for g in rbp if g not in s2i]
    assert not missing, f"no GENCODE v32 ID for {missing}"
    ids = [s2i[g] for g in rbp]
    a = ad.read_h5ad(SR)
    absent = [g for g, i in zip(rbp, ids) if i not in a.var_names]
    assert not absent, f"not in the short-read matrix: {absent}"
    X = sp.csr_matrix(a.X)
    total = np.asarray(X.sum(1)).ravel()
    Xr = X[:, a.var_names.get_indexer(ids)]

    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
    conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
    rows, cols = [], []
    ci = {c: i for i, c in enumerate(ct.cell_type)}
    for j, c in enumerate(a.obs.cell_type.astype(str).values):
        if c in ci:
            rows.append(ci[c]); cols.append(j)
    for j, s in enumerate(a.obs.developmental_system.astype(str).values):
        if s in SYSTEMS:
            rows.append(len(ct) + SYSTEMS.index(s)); cols.append(j)
    K = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(conds), X.shape[0]))
    counts = np.asarray((K @ Xr).todense(), np.float64)
    lib = K @ total
    log_cpm = np.log1p(counts / lib[:, None] * 1e6)
    train = np.zeros(len(conds), bool); train[:len(ct)] = ~ct.held_out.values
    mu, sd = log_cpm[train].mean(0), log_cpm[train].std(0)
    sd[sd == 0] = 1.0
    z = (log_cpm - mu) / sd
    held = np.zeros(len(conds), bool); held[:len(ct)] = ct.held_out.values
    np.savez_compressed(OUT / "rbp_expression.npz", rbp_names=np.asarray(rbp), rbp_ids=np.asarray(ids),
                        conditions=np.asarray(conds), log_cpm=log_cpm.astype(np.float32), z=z.astype(np.float32),
                        held_out=held, train=train)
    sv = np.linalg.svd(z[train] - z[train].mean(0), compute_uv=False) ** 2
    frac = np.cumsum(sv) / sv.sum()
    summary = dict(rbps=len(rbp), conditions=len(conds), training_cell_types=int(train.sum()),
                   components_for_90pct_variance_training_types=int(np.searchsorted(frac, 0.9) + 1),
                   participation_ratio=float(sv.sum() ** 2 / (sv ** 2).sum()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
