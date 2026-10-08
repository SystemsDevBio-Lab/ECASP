#!/usr/bin/env python3
"""Paired comparison of two sets of CV runs (same fold and seed). Usage: python compare_runs.py <glob A> <glob B> [metric]
metric: corr (logit scale, default) or corr_usage_scale"""
import glob, json, sys
import numpy as np
R = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2/runs"
met = sys.argv[3] if len(sys.argv) > 3 else "corr"
load = lambda p: {(d["fold"], d["seed"]): d for d in (json.load(open(f)) for f in glob.glob(f"{R}/{p}.json"))}
A, B = load(sys.argv[1]), load(sys.argv[2]); common = sorted(set(A) & set(B))
print(f"{sys.argv[1]} vs {sys.argv[2]}: {len(common)} paired runs")
for k in ["training_cell_types", "held_out_cell_types", "high_dtu_genes_training_cell_types", "high_dtu_genes_held_out_cell_types"]:
    a = np.array([A[x][k][met] for x in common if A[x][k].get(met) is not None and B[x][k].get(met) is not None])
    b = np.array([B[x][k][met] for x in common if A[x][k].get(met) is not None and B[x][k].get(met) is not None])
    if len(a) == 0: continue
    g = a - b
    print(f"   {k:38s} A {a.mean():.4f}  B {b.mean():.4f}  A-B mean {g.mean():+.4f} min {g.min():+.4f} positive {int((g > 0).sum())}/{len(g)}")
