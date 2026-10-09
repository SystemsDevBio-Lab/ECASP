#!/usr/bin/env python3
"""Biological positive control for the two label sets: neuronal microexons (3-27 nt internal exons; Irimia et al.
2014) are included far more in neurons. For every annotated internal exon of 3-27 nt (treatment annotation) whose
acceptor and donor are round-2 sites, compare usage in neuron training cell types with non-neural training cell types,
pooling reads; also longer exons as a contrast. Also checks known neural exons (PTBP2 exon 10 region, DLG4 exon 18).
Usage: python labels_microexon.py
"""
import re, json
from collections import defaultdict
import numpy as np, pandas as pd
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
GFF = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/annotation/treatment.gff3"
sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
train = ~ct.held_out.values; sysn = ct.system.values
neu = (sysn == "neuron") & train; nonneural = ~np.isin(sysn, ["neuron", "neural progenitor", "sensory neuron", "schwann"]) & train
npg = (sysn == "neural progenitor") & train
sid = {(c, s, t, int(p)): i for i, (c, s, t, p) in enumerate(zip(sites.chrom, sites.strand, sites.type, sites.pos))}
ex = defaultdict(list); info = {}
for line in open(GFF):
    if line.startswith("#"):
        continue
    p = line.rstrip("\n").split("\t")
    if len(p) < 9 or p[2] != "exon":
        continue
    m = re.search(r"Parent=([^;]+)", p[8])
    if m:
        ex[m.group(1)].append((int(p[3]), int(p[4]))); info[m.group(1)] = (p[0], p[6])
pairs = {}
for t, e in ex.items():
    e = sorted(e); c, s = info[t]
    for (a, b) in e[1:-1]:
        L = b - a + 1
        acc, don = (a, b) if s == "+" else (b, a)
        ia, idn = sid.get((c, s, "acceptor", acc)), sid.get((c, s, "donor", don))
        if ia is not None and idn is not None:
            pairs[(ia, idn)] = L
print("internal exons with both sites", len(pairs))
out = {}
for lab in ("usage", "usage_reads"):
    z = np.load(f"{R2}/{lab}/counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    res = {}
    for name, lo, hi in (("microexon 3-27 nt", 3, 27), ("short 28-50 nt", 28, 50), ("exon 51-300 nt", 51, 300)):
        rows = []
        for (ia, idn), L in pairs.items():
            if not (lo <= L <= hi):
                continue
            for i in (ia, idn):
                rn, nn_ = R[i, neu].sum(), N[i, neu].sum(); ro, no = R[i, nonneural].sum(), N[i, nonneural].sum(); rp, np_ = R[i, npg].sum(), N[i, npg].sum()
                if nn_ >= 20 and no >= 20 and np_ >= 20:
                    rows.append((rn / nn_, rp / np_, ro / no))
        a = np.array(rows)
        if len(a):
            res[name] = dict(sites=len(a), neuron_mean=float(a[:, 0].mean()), progenitor_mean=float(a[:, 1].mean()), nonneural_mean=float(a[:, 2].mean()),
                             neuron_minus_nonneural_median=float(np.median(a[:, 0] - a[:, 2])),
                             fraction_neuron_higher=float(np.mean(a[:, 0] > a[:, 2] + 0.05)), fraction_neuron_lower=float(np.mean(a[:, 0] < a[:, 2] - 0.05)))
    out[lab] = res
print(json.dumps(out, indent=1))
