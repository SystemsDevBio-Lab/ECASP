#!/usr/bin/env python3
"""Sequence windows for the trainable site encoder: +-400 nt around every round-2 site, in transcript orientation,
encoded 0-3 for A, C, G, T and 4 for N. Output: round2/embed/site_seq_400.npy [n_sites, 801] uint8.
Usage: python round2_seq.py"""
from pathlib import Path
import numpy as np, pandas as pd
from Bio import SeqIO
BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008"); W = 400
code = np.full(256, 4, np.uint8)
for i, c in enumerate("ACGT"):
    code[ord(c)] = i; code[ord(c.lower())] = i
comp = np.array([3, 2, 1, 0, 4], np.uint8)
sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
out = np.full((len(sites), 2 * W + 1), 4, np.uint8)
need = set(sites.chrom)
for rec in SeqIO.parse("/home1/xyf/data/openspliceai_data/fasta/genome.fa", "fasta"):
    if rec.id not in need:
        continue
    g = code[np.frombuffer(str(rec.seq).encode(), np.uint8)]
    m = np.nonzero(sites.chrom.values == rec.id)[0]
    for i in m:
        p = int(sites.pos.values[i]) - 1  # 0-based
        a, b = p - W, p + W + 1
        w = g[max(a, 0):min(b, len(g))]
        w = np.concatenate([np.full(max(0, -a), 4, np.uint8), w, np.full(max(0, b - len(g)), 4, np.uint8)])
        out[i] = w if sites.strand.values[i] == "+" else comp[w[::-1]]
    print(rec.id, len(m), flush=True)
np.save(BASE / "round2/embed/site_seq_400.npy", out)
# sanity: donor sites should be followed by GT (or GC/AT), acceptors preceded by AG (or AC)
d = sites.type.values == "donor"
dn = out[d][:, W + 1:W + 3]; ac = out[~d][:, W - 2:W]
s = lambda x: "".join("ACGTN"[v] for v in x)
from collections import Counter
print("donor +1+2:", Counter(s(x) for x in dn[:20000]).most_common(3), "| acceptor -2-1:", Counter(s(x) for x in ac[:20000]).most_common(3))
