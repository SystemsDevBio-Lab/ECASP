#!/usr/bin/env python3
"""Developmental-system marker genes for the ECASP expression input, by the submitted rule (2026-11-24).

Submitted rule (OpenSpliceAI/scripts/get_specific_genes_by_tissue.ipynb, cells 3-4, 7, 10; Methods "top 30
differentially expressed genes"): short-read counts, sc.pp.filter_genes(min_cells=1), normalize_total(1e4), log1p,
sc.tl.rank_genes_groups(groupby developmental_system, reference "rest", method t-test, all genes), then the 30 genes
with the highest score in each system; the union over systems (351 genes in the notebook) joined the 404-gene RBP list.

--source old     : /home1/xyf/data/h5ad/NGS_genename.h5ad, every cell with a system label (the submitted input);
                   reproduction check against the 351 markers implied by data/tissue_expression_features_scaled.csv.
--source record  : data of record (Multi_Omic/data/gene_matrix_Illumina/gene_matrix_Illumina.h5ad, identical to
                   /home2/xyf/data/20260408_paired_Illumina_ONT_matrix), cells with in_system == 1 in the 15 model
                   systems (the 10 PGC cells are left out); genes renamed to the symbols of NGS_genename.h5ad.

Output: round2/markers/markers_<source>.tsv (system, rank, gene, score, logfc) and markers_<source>.json (union).
Usage: python thp_off_exec.py <scanpy python> marker_recompute.py --source old|record
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

OLD = "/home1/xyf/data/h5ad/NGS_genename.h5ad"
REC = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/gene_matrix_Illumina.h5ad"
OUT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2/markers")
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
TOP = 30


def load(source):
    if source == "old":
        a = ad.read_h5ad(OLD)
        a = a[a.obs.developmental_system.notna()].copy()
    else:
        a = ad.read_h5ad(REC)
        keep = (a.obs.in_system.astype(int).values == 1) & a.obs.developmental_system.isin(SYSTEMS).values
        a = a[keep].copy()
        v = ad.read_h5ad(OLD, backed="r").var
        id2sym = dict(zip(v["gene_ids"].astype(str), v.index.astype(str)))
        missing = [g for g in a.var_names if g not in id2sym]
        assert not missing, (len(missing), missing[:5])
        a.var_names = [id2sym[g] for g in a.var_names]
        a.var_names_make_unique()
    a.obs["developmental_system"] = a.obs.developmental_system.astype(str).astype("category")
    a.X = a.X.astype(np.float32)
    return a


def main():
    p = argparse.ArgumentParser(); p.add_argument("--source", choices=["old", "record"], required=True); args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    a = load(args.source)
    n_cells = a.obs.developmental_system.value_counts().to_dict()
    print(args.source, a.shape, n_cells, flush=True)
    sc.pp.filter_genes(a, min_cells=1)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, groupby="developmental_system", reference="rest", n_genes=a.n_vars, method="t-test",
                            use_raw=False)
    df = sc.get.rank_genes_groups_df(a, group=None)
    df = df.sort_values(["group", "scores"], ascending=[True, False])
    top = df.groupby("group", observed=True).head(TOP).copy()
    top["rank"] = top.groupby("group", observed=True).cumcount() + 1
    top = top.rename(columns={"group": "system", "names": "gene", "scores": "score", "logfoldchanges": "logfc"})
    top[["system", "rank", "gene", "score", "logfc"]].to_csv(OUT / f"markers_{args.source}.tsv", sep="\t", index=False)
    union = sorted(set(top.gene))
    # also keep ranks 31-60 per system, to see how close dropped genes were
    df.groupby("group", observed=True).head(100).to_csv(OUT / f"ranks100_{args.source}.tsv", sep="\t", index=False)
    json.dump({"source": args.source, "n_cells": {k: int(v) for k, v in n_cells.items()}, "n_genes_tested": int(a.n_vars),
               "union": union}, open(OUT / f"markers_{args.source}.json", "w"), indent=1)
    print("union", len(union), flush=True)


if __name__ == "__main__":
    main()
