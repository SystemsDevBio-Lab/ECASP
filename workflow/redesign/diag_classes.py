#!/usr/bin/env python3
"""Diagnostics for round 2: where is the cell-type deviation signal, and how close is the model to the ceiling?

1. Event class of each site (analysis only, never a model input), from our transcript models: a donor that is the
   first intron's donor in every transcript using it -> "first_exon_donor"; an acceptor that is the last intron's
   acceptor in every using transcript -> "last_exon_acceptor"; otherwise "internal" (or "mixed" if both roles occur).
2. Ceiling of the main metric: cells of each cell type are split at random into two halves; observed deviations
   (clipped logit usage minus the mean over covered training cell types) are correlated between halves over pairs
   with >= 150 spanning reads in the full data; Spearman-Brown gives the reliability r_full, and sqrt(r_full) is the
   highest correlation any predictor can reach against the full-data observation.
Outputs round2/diag/site_classes.tsv and half_counts.npz.
Usage: python diag_classes.py
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_usage import join_annotation, TX_H5AD, LR_GTF, BASE  # noqa: E402

OUT = BASE / "round2/diag"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
    key = {(c, s, t, p): i for i, (c, s, t, p) in enumerate(zip(sites.chrom, sites.strand, sites.type, sites.pos))}
    genes = set(sites.gene)
    tx = ad.read_h5ad(TX_H5AD)
    tx = tx[:, tx.var.associated_gene.isin(list(genes)).values]
    tnames = np.asarray(tx.var_names)
    ex = defaultdict(list); info = {}; pat = re.compile(r'transcript_id "([^"]+)"'); keep = set(tnames)
    with open(LR_GTF) as f:
        for line in f:
            if "\texon\t" not in line:
                continue
            p = line.split("\t", 9); m = pat.search(p[8])
            if m and m.group(1) in keep:
                ex[m.group(1)].append((int(p[3]), int(p[4]))); info[m.group(1)] = (p[0], p[6])
    roles = defaultdict(set)
    for t, e in ex.items():
        c, s = info[t]; e = sorted(e); k = len(e) - 1
        for i, ((_, e1), (s2, _)) in enumerate(zip(e[:-1], e[1:])):
            # intron index in transcription order
            j = i if s == "+" else k - 1 - i
            d, a = (e1, s2) if s == "+" else (s2, e1)
            if (c, s, "donor", d) in key:
                roles[key[(c, s, "donor", d)]].add("first" if j == 0 else "other")
            if (c, s, "acceptor", a) in key:
                roles[key[(c, s, "acceptor", a)]].add("last" if j == k - 1 else "other")
    cls = []
    for i, t in enumerate(sites.type):
        r = roles.get(i, set())
        if t == "donor":
            cls.append("first_exon_donor" if r == {"first"} else ("mixed" if "first" in r else "internal"))
        else:
            cls.append("last_exon_acceptor" if r == {"last"} else ("mixed" if "last" in r else "internal"))
    sites["event_class"] = cls
    sites[["event_class"]].to_csv(OUT / "site_classes.tsv", sep="\t", index=False)
    print(sites.event_class.value_counts().to_dict(), flush=True)

    # random cell halves per cell type
    ann = join_annotation(tx.obs_names)
    X = sp.csr_matrix(tx.X)
    rng = np.random.default_rng(11)
    half = rng.random(len(ann)) < 0.5
    ci = {c: i for i, c in enumerate(ct.cell_type)}
    lab = ann.cell_type.astype(str).map(ci)
    ok = lab.notna().values
    rows = (lab[ok].astype(int).values * 2 + half[ok].astype(int))
    K = sp.csr_matrix((np.ones(ok.sum(), np.float32), (rows, np.nonzero(ok)[0])), shape=(2 * len(ct), X.shape[0]))
    C = sp.csr_matrix(K @ X)
    # rebuild site incidence exactly as round2_usage does
    tg = tx.var.associated_gene.values
    by_gene = defaultdict(list)
    for j, g in enumerate(tg):
        by_gene[g].append(j)
    gene_of_site = sites.gene.values
    U_r, U_c, P_r, P_c = [], [], [], []
    site_by_gene = defaultdict(list)
    for i, g in enumerate(gene_of_site):
        site_by_gene[g].append(i)
    for g, idx in site_by_gene.items():
        c0, s0 = sites.chrom.values[idx[0]], sites.strand.values[idx[0]]
        js = [j for j in by_gene.get(g, []) if tnames[j] in ex and info[tnames[j]] == (c0, s0)]
        span = {j: (min(a for a, _ in ex[tnames[j]]), max(b for _, b in ex[tnames[j]])) for j in js}
        use = defaultdict(set)
        for j in js:
            e = sorted(ex[tnames[j]])
            for (_, e1), (s2, _) in zip(e[:-1], e[1:]):
                d, a = (e1, s2) if s0 == "+" else (s2, e1)
                use[("donor", d)].add(j); use[("acceptor", a)].add(j)
        for i in idx:
            for j in use.get((sites.type.values[i], sites.pos.values[i]), ()):
                U_r.append(j); U_c.append(i)
            p = sites.pos.values[i]
            for j in js:
                if span[j][0] <= p <= span[j][1]:
                    P_r.append(j); P_c.append(i)
    nS = len(sites)
    S_use = sp.csr_matrix((np.ones(len(U_r), np.float32), (U_r, U_c)), shape=(len(tnames), nS))
    S_span = sp.csr_matrix((np.ones(len(P_r), np.float32), (P_r, P_c)), shape=(len(tnames), nS))
    RA = np.asarray((C @ S_use).todense(), np.float32).reshape(len(ct), 2, nS)
    NA = np.asarray((C @ S_span).todense(), np.float32).reshape(len(ct), 2, nS)
    full = np.load(BASE / "round2/usage/counts.npz")
    assert np.allclose(RA.sum(1), full["site_reads"][:len(ct)], atol=1e-2), "half counts do not add up to the full counts"
    np.savez_compressed(OUT / "half_counts.npz", R=RA, N=NA)
    print("saved half counts", RA.shape, flush=True)


if __name__ == "__main__":
    main()
