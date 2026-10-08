#!/usr/bin/env python3
"""Summarize round-2 CV runs: per design, mean correlation over folds and seeds, and the paired gain over a reference
design (same fold, same seed), for all sites and for sites in high-DTU genes, training and held-out cell types.
Usage: python summarize_cv.py <tag> <reference design_inputs> <design_inputs> [...]
"""
import glob, json, sys
import numpy as np
R = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2/runs"
tag, ref, others = sys.argv[1], sys.argv[2], sys.argv[3:]
MET = "corr_usage_scale" if tag.endswith("@u") else "corr"
tag = tag.replace("@u", "")
keys = ["training_cell_types", "held_out_cell_types", "high_dtu_genes_training_cell_types", "high_dtu_genes_held_out_cell_types"]
def load(di):
    out = {}
    for f in glob.glob(f"{R}/{di}_fold[0-4]_seed*_{tag}.json"):
        d = json.load(open(f)); out[(d["fold"], d["seed"])] = d
    return out
refd = load(ref)
for di in [ref] + others:
    d = load(di)
    print(f"== {di}: {len(d)} runs")
    for k in keys:
        v = np.array([d[x][k][MET] for x in sorted(d) if k in d[x] and d[x][k].get(MET) is not None])
        line = f"   {k:38s} mean {v.mean():.4f} (min {v.min():.4f})"
        if di != ref:
            common = sorted(set(d) & set(refd))
            g = np.array([d[x][k][MET] - refd[x][k][MET] for x in common if k in d[x] and k in refd[x] and d[x][k].get(MET) is not None and refd[x][k].get(MET) is not None])
            line += f" | gain over {ref}: mean {g.mean():+.4f}, min {g.min():+.4f}, positive {int((g > 0).sum())}/{len(g)}"
        print(line)
