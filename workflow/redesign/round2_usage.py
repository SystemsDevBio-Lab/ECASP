#!/usr/bin/env python3
"""Round 2 labels (ECASP_IMPROVEMENT_PLAN_zh.md, item 17): site-local usage counts per condition.

For every splice site that is labelled in the round-1 treatment datasets (all splits) and used by at least one of our
confident long-read transcripts, and for every condition (the 145 cell types of cell_types.tsv, and the 15 systems
using all of their cells), this writes
  site_reads[condition, site] = reads of transcripts that use the site
  span_reads[condition, site] = reads of transcripts whose model spans the site's position (start <= pos <= end)
so usage = site_reads / span_reads. 3'-truncated transcripts that end before a site do not count against it.

Transcripts: the confident ones assigned to the reference protein-coding genes, on the gene's chromosome and strand.
Cell annotation: the short-read cell table, joined to the long-read matrix by sample and barcode.
Output (round2/usage/): sites.tsv, counts.npz (site_reads, span_reads, conditions), summary.json
Usage: python round2_usage.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
OUT = BASE / "round2/usage"
TX_H5AD = "/home2/xyf/project/OpenSpliceAI/Final_data/mat_isoquant_uniquebam_mergedgtf_filter.new_gene_transcript_id.h5ad"
LR_GTF = "/home2/xyf/project/OpenSpliceAI/Final_data/20260110_OUT.transcript_models_reid.sorted.gtf"
META = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/cell_meta_final.aligned.tsv"
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]


def treatment_sites():
    """{gene: (chrom, strand, {(cls, genomic_pos)})} from the treatment datafiles; also gene -> split."""
    out, split = {}, {}
    for sp_ in ("train", "validation", "test"):
        with h5py.File(BASE / f"datasets/treatment/datafile_{sp_}.h5", "r") as f:
            for n, c, s, a, b, lab in zip(f["NAME"][:], f["CHROM"][:], f["STRAND"][:], f["TX_START"][:], f["TX_END"][:], f["LABEL"][:]):
                n, c, s, a, b = n.decode(), c.decode(), s.decode(), int(a), int(b)
                L = np.frombuffer(lab, np.uint8) - 48
                offs = np.nonzero(L)[0]
                g = a + offs if s == "+" else b - offs
                out[n] = (c, s, {(int(L[o]), int(p)) for o, p in zip(offs, g)})
                split[n] = sp_
    return out, split


def join_annotation(names):
    m = pd.read_csv(META, sep="\t", usecols=["cell_id", "developmental_system", "cell_type"])
    m["sample"] = m.cell_id.str.rsplit("_", n=1).str[0]; m["bc"] = m.cell_id.str.rsplit("_", n=1).str[1]
    old_s = np.asarray([x.rsplit("-", 1)[0] for x in names]); old_b = np.asarray([x.rsplit("-", 1)[1] for x in names])
    new_sets = m.groupby("sample").bc.apply(set)
    smap = {o: max(new_sets.index, key=lambda n: len(set(old_b[old_s == o]) & new_sets[n])) for o in np.unique(old_s)}
    assert len(set(smap.values())) == len(smap)
    key = [f"{smap[s]}_{b}" for s, b in zip(old_s, old_b)]
    m = m.set_index("cell_id")
    return m.loc[key].reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tsites, gsplit = treatment_sites()
    print("genes in treatment datasets", len(tsites), flush=True)
    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
    tx = ad.read_h5ad(TX_H5AD)
    tx = tx[:, tx.var.associated_gene.isin(list(tsites)).values]
    ann = join_annotation(tx.obs_names)
    X = sp.csr_matrix(tx.X)
    tnames = np.asarray(tx.var_names); tgene = tx.var.associated_gene.values

    # condition membership: 145 cell types, then 15 systems (all cells of the system)
    conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
    rows, cols = [], []
    ci = {c: i for i, c in enumerate(ct.cell_type)}
    for j, c in enumerate(ann.cell_type.astype(str).values):
        if c in ci:
            rows.append(ci[c]); cols.append(j)
    for j, s in enumerate(ann.developmental_system.astype(str).values):
        if s in SYSTEMS:
            rows.append(len(ct) + SYSTEMS.index(s)); cols.append(j)
    K = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(conds), X.shape[0]))
    C = np.asarray((K @ X).todense(), np.float32)  # [conditions, transcripts]
    print("aggregated reads", C.shape, flush=True)

    ex = defaultdict(list); info = {}; pat = re.compile(r'transcript_id "([^"]+)"'); keep = set(tnames)
    with open(LR_GTF) as f:
        for line in f:
            if "\texon\t" not in line:
                continue
            p = line.split("\t", 9); m = pat.search(p[8])
            if m and m.group(1) in keep:
                ex[m.group(1)].append((int(p[3]), int(p[4]))); info[m.group(1)] = (p[0], p[6])

    by_gene = defaultdict(list)
    for j, g in enumerate(tgene):
        by_gene[g].append(j)
    U_r, U_c, P_r, P_c, site_rows = [], [], [], [], []
    for g, js in by_gene.items():
        chrom, strand, labelled = tsites[g]
        js = [j for j in js if tnames[j] in ex and info[tnames[j]] == (chrom, strand)]
        if not js:
            continue
        span = {j: (min(a for a, _ in ex[tnames[j]]), max(b for _, b in ex[tnames[j]])) for j in js}
        use = defaultdict(set)
        for j in js:
            e = sorted(ex[tnames[j]])
            for (s1, e1), (s2, _) in zip(e[:-1], e[1:]):
                d, a = (e1, s2) if strand == "+" else (s2, e1)
                use[(2, d)].add(j); use[(1, a)].add(j)
        for (cls, pos), users in use.items():
            if (cls, pos) not in labelled:
                continue  # non-canonical intron, excluded jitter site, or outside the labelled gene
            si = len(site_rows)
            site_rows.append((g, chrom, strand, "donor" if cls == 2 else "acceptor", pos, gsplit[g], len(users)))
            for j in users:
                U_r.append(j); U_c.append(si)
            for j in js:
                if span[j][0] <= pos <= span[j][1]:
                    P_r.append(j); P_c.append(si)
    nS = len(site_rows)
    S_use = sp.csr_matrix((np.ones(len(U_r), np.float32), (U_r, U_c)), shape=(len(tnames), nS))
    S_span = sp.csr_matrix((np.ones(len(P_r), np.float32), (P_r, P_c)), shape=(len(tnames), nS))
    R = np.asarray((sp.csr_matrix(C) @ S_use).todense(), np.float32)
    N = np.asarray((sp.csr_matrix(C) @ S_span).todense(), np.float32)
    assert (R <= N + 1e-3).all()
    sites = pd.DataFrame(site_rows, columns=["gene", "chrom", "strand", "type", "pos", "split", "n_using_transcripts"])
    sites.to_csv(OUT / "sites.tsv", sep="\t", index=False)
    np.savez_compressed(OUT / "counts.npz", site_reads=R, span_reads=N, conditions=np.asarray(conds))
    n_ct = len(ct)
    cov150 = (N[:n_ct] >= 150)
    summary = dict(sites=nS, sites_by_split=sites.split.value_counts().to_dict(), conditions=len(conds),
                   cell_type_site_pairs_with_150_spanning_reads=int(cov150.sum()),
                   training_cell_type_pairs_150=int(cov150[~ct.held_out.values].sum()),
                   held_out_cell_type_pairs_150=int(cov150[ct.held_out.values].sum()),
                   median_pooled_usage=float(np.median(R[:n_ct].sum(0) / np.maximum(N[:n_ct].sum(0), 1))))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
