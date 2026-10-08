#!/usr/bin/env python3
"""Site-local usage of the round-2 sites in GTEx v8 adult tissues, from STAR junction read counts.

For each site and tissue (all samples of the tissue summed):
  site_reads = reads of junctions that end at the site (donor: the exonic base before the intron; acceptor: the
               exonic base after it, on the gene's strand)
  span_reads = site_reads + reads of junctions on the same strand whose intron covers the site position
which mirrors the long-read definition (transcripts using the site / transcripts spanning it).
Junction strand comes from its gene (GENCODE IDs without version, strand from GENCODE v32).
RBP condition vectors: log1p of GTEx median TPM per tissue for the 356 RBPs, standardized across tissues.

Inputs are read from the download directory (external data); outputs go to round2/gtex/.
Usage: python -I gtex_usage.py
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
DL = BASE / "external/gtex_v8_download"
OUT = BASE / "round2/gtex"
GTF = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"


def gene_strands():
    st = {}
    with open(GTF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] == "gene":
                st[p[8].split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]] = p[6]
    return st


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    attr = pd.read_csv(DL / "GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt", sep="\t", usecols=["SAMPID", "SMTSD"])
    tissue_of = dict(zip(attr.SAMPID, attr.SMTSD))
    with gzip.open(DL / "GTEx_Analysis_2017-06-05_v8_STARv2.5.3a_junctions.gct.gz", "rt") as f:
        f.readline(); f.readline(); header = f.readline().rstrip("\n").split("\t")
    samples = header[2:]
    tissues = sorted({tissue_of[s] for s in samples if s in tissue_of})
    tidx = np.array([tissues.index(tissue_of[s]) if s in tissue_of else -1 for s in samples])
    M = np.zeros((len(samples), len(tissues)), np.float32)
    M[np.nonzero(tidx >= 0)[0], tidx[tidx >= 0]] = 1
    cache = OUT / "junction_by_tissue.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); names, genes, C = list(z["names"]), list(z["genes"]), z["C"]
        counts = None
    else:
        names, genes, counts = [], [], []
    valid = tidx >= 0; tv = tidx[valid]
    with gzip.open(DL / "GTEx_Analysis_2017-06-05_v8_STARv2.5.3a_junctions.gct.gz", "rt") as f:
        if counts is None:
            f = iter(())
        for _ in range(3 if counts is not None else 0):
            f.readline()
        for k, line in enumerate(f):
            a = line.index("\t"); b = line.index("\t", a + 1)
            names.append(line[:a]); genes.append(line[a + 1:b])
            v = np.fromstring(line[b + 1:], dtype=np.float64, sep="\t")
            counts.append(np.bincount(tv, weights=v[valid], minlength=len(tissues)).astype(np.float32))
            if k % 20000 == 0:
                print("junction rows", k, flush=True)
    counts = [np.stack(counts)] if counts is not None else None
    if counts is not None:
        C = np.concatenate(counts)  # [junctions, tissues]
        np.savez_compressed(cache, names=np.array(names), genes=np.array(genes), C=C)
    st = gene_strands()
    parts = [n.split("_") for n in names]
    chrom = np.array([p[0] for p in parts]); start = np.array([int(p[1]) for p in parts]); end = np.array([int(p[2]) for p in parts])
    strand = np.array([st.get(g.split(".")[0], ".") for g in genes])
    keep = strand != "."
    print(f"junctions {len(names)}, with a known gene strand {keep.sum()}, tissues {len(tissues)}", flush=True)

    sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
    use = np.zeros((len(sites), len(tissues)), np.float32); cov = np.zeros_like(use)
    for (c, s), g in sites.groupby(["chrom", "strand"]):
        m = keep & (chrom == c) & (strand == s)
        if not m.any():
            continue
        js, je, jc = start[m], end[m], C[m].astype(np.float64)  # float64: cumulative sums reach ~1e9
        don = js - 1 if s == "+" else je + 1
        acc = je + 1 if s == "+" else js - 1
        # reads ending at each site
        dsum, asum = defaultdict(lambda: 0), defaultdict(lambda: 0)
        for arr, store in ((don, dsum), (acc, asum)):
            order = np.argsort(arr); a_s = arr[order]; c_s = jc[order]
            uniq, first = np.unique(a_s, return_index=True)
            sums = np.add.reduceat(c_s, first, axis=0)
            for u_, v in zip(uniq, sums):
                store[int(u_)] = v
        # reads of introns covering a position: sum over js <= p minus sum over je < p
        os_ = np.argsort(js); cs = np.vstack([np.zeros((1, C.shape[1])), np.cumsum(jc[os_], 0)])
        oe = np.argsort(je); ce = np.vstack([np.zeros((1, C.shape[1])), np.cumsum(jc[oe], 0)])
        pos = g.pos.values
        covering = cs[np.searchsorted(js[os_], pos, side="right")] - ce[np.searchsorted(je[oe], pos, side="left")]
        for r, (i, p, t) in enumerate(zip(g.index, pos, g.type.values)):
            u = (dsum if t == "donor" else asum).get(int(p))
            u = np.zeros(C.shape[1]) if u is None else u
            use[i] = u; cov[i] = u + covering[r]
    tpm = pd.read_csv(DL / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz", sep="\t", skiprows=2)
    tpm["gid"] = tpm.Name.str.split(".").str[0]
    tpm = tpm[~tpm.Name.str.contains("_PAR_Y")].drop_duplicates("gid")
    e = np.load(BASE / "round2/condition/rbp_expression.npz", allow_pickle=True)
    rbp_ids = list(e["rbp_ids"]); t2 = tpm.set_index("gid").reindex(rbp_ids)
    missing = [r for r, i in zip(e["rbp_names"], rbp_ids) if t2.loc[i].isna().all()]
    X = np.log1p(t2[tissues].fillna(0).to_numpy(np.float64).T)  # [tissues, rbps]
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    np.savez_compressed(OUT / "gtex_counts.npz", site_reads=use.T, span_reads=cov.T, tissues=np.array(tissues),
                        rbp_log_tpm=X.astype(np.float32), rbp_z=Z.astype(np.float32))
    covd = cov >= 150
    print(json.dumps({"tissues": len(tissues), "sites_with_150_reads_in_any_tissue": int(covd.any(1).sum()),
                      "site_tissue_pairs_150": int(covd.sum()), "rbps_missing_in_gtex": missing}, indent=1))


if __name__ == "__main__":
    main()
