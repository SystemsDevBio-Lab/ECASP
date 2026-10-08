#!/usr/bin/env python3
"""Optional round-2 site input (ECASP_IMPROVEMENT_PLAN_zh.md, item 14): gene structure predicted by the frozen round-1
treatment model from sequence alone, read off its acceptor and donor probability tracks around each site.

All coordinates are along the strand-oriented gene sequence (upstream = 5' of the site). Per site:
  - log distance to the nearest predicted acceptor and donor upstream and downstream, at probability >= 0.5 and >= 0.1
    (no such site within the gene: distance set to 1e5), plus an indicator for "none in the gene"
  - strongest same-type prediction within 3-50 nt and 51-300 nt (competing alternative 5' or 3' sites)
  - number of same-type and other-type predictions >= 0.1 within +-1 kb and +-5 kb, and summed probabilities there
  - log length of the predicted exon and intron that the site borders (acceptor: next donor downstream / previous donor
    upstream; donor: previous acceptor upstream / next acceptor downstream), threshold 0.1
  - relative position along the gene, log gene length, own-class probability at the site
Output: round2/embed/structure_features.npy [n_sites, n_features] float32 and structure_feature_names.txt
Usage: python round2_structure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
FAR = 1e5


def nearest(sorted_pos, x):
    """Distances to the nearest element strictly upstream (< x) and strictly downstream (> x)."""
    i = np.searchsorted(sorted_pos, x, side="left"); j = np.searchsorted(sorted_pos, x, side="right")
    up = np.where(i > 0, x - sorted_pos[np.maximum(i - 1, 0)], FAR) if len(sorted_pos) else np.full(len(x), FAR)
    dn = np.where(j < len(sorted_pos), sorted_pos[np.minimum(j, len(sorted_pos) - 1)] - x, FAR) if len(sorted_pos) else np.full(len(x), FAR)
    return up.astype(np.float64), dn.astype(np.float64)


def window_max(track, x, lo, hi):
    out = np.zeros(len(x))
    for k, p in enumerate(x):
        a = track[max(0, p - hi):max(0, p - lo + 1)]; b = track[p + lo:p + hi + 1]
        out[k] = max(a.max() if len(a) else 0.0, b.max() if len(b) else 0.0)
    return out


def main():
    sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
    cls = np.where(sites.type.values == "donor", 2, 1)
    feats, names = None, None
    for split in ("train", "validation", "test"):
        z = np.load(BASE / f"round2/embed/tracks_{split}.npz")
        t = {k: z[k] for k in z.files}  # read every array once; indexing the npz file reloads the array each time
        gidx = {g: i for i, g in enumerate(t["genes"])}
        sub = np.nonzero(sites.split.values == split)[0]
        by_gene = {}
        for s in sub:
            by_gene.setdefault(gidx[sites.gene.values[s]], []).append(s)
        for g, ss in by_gene.items():
            o0, o1 = t["offsets"][g], t["offsets"][g + 1]
            acc = t["acceptor"][o0:o1].astype(np.float32); don = t["donor"][o0:o1].astype(np.float32)
            L = len(acc); ss = np.asarray(ss)
            p = sites.pos.values[ss]
            x = (p - t["start"][g]) if t["strand"][g] == "+" else (t["end"][g] - p)
            c = cls[ss]
            cols = {}
            for thr in (0.5, 0.1):
                pa, pd_ = np.nonzero(acc >= thr)[0], np.nonzero(don >= thr)[0]
                for nm, arr in (("acceptor", pa), ("donor", pd_)):
                    up, dn = nearest(arr, x)
                    cols[f"log_dist_up_{nm}_{thr}"] = np.log1p(up); cols[f"log_dist_down_{nm}_{thr}"] = np.log1p(dn)
                    cols[f"none_up_{nm}_{thr}"] = (up >= FAR).astype(float); cols[f"none_down_{nm}_{thr}"] = (dn >= FAR).astype(float)
            for k_lo, k_hi in ((3, 50), (51, 300)):
                ma = window_max(acc, x, k_lo, k_hi); md = window_max(don, x, k_lo, k_hi)
                cols[f"same_type_max_{k_lo}_{k_hi}"] = np.where(c == 1, ma, md)
                cols[f"other_type_max_{k_lo}_{k_hi}"] = np.where(c == 1, md, ma)
            ca = np.concatenate([[0], np.cumsum(acc)]); cd = np.concatenate([[0], np.cumsum(don)])
            na = np.concatenate([[0], np.cumsum(acc >= 0.1)]); nd = np.concatenate([[0], np.cumsum(don >= 0.1)])
            for w in (1000, 5000):
                a_, b_ = np.clip(x - w, 0, L), np.clip(x + w + 1, 0, L)
                sa, sd_ = ca[b_] - ca[a_], cd[b_] - cd[a_]; ka, kd = na[b_] - na[a_], nd[b_] - nd[a_]
                cols[f"same_type_sum_{w}"] = np.where(c == 1, sa, sd_); cols[f"other_type_sum_{w}"] = np.where(c == 1, sd_, sa)
                cols[f"same_type_count_{w}"] = np.log1p(np.where(c == 1, ka, kd)); cols[f"other_type_count_{w}"] = np.log1p(np.where(c == 1, kd, ka))
            # exon and intron bordered by the site (threshold 0.1)
            pa, pd_ = np.nonzero(acc >= 0.1)[0], np.nonzero(don >= 0.1)[0]
            ua, da = nearest(pa, x); ud, dd = nearest(pd_, x)
            cols["log_exon_len"] = np.log1p(np.where(c == 1, dd, ua))
            cols["log_intron_len"] = np.log1p(np.where(c == 1, ud, da))
            cols["rel_position"] = x / max(L, 1); cols["log_gene_len"] = np.full(len(x), np.log1p(L))
            cols["own_prob"] = np.where(c == 1, acc[np.clip(x, 0, L - 1)], don[np.clip(x, 0, L - 1)])
            if feats is None:
                names = list(cols); feats = np.zeros((len(sites), len(names)), np.float32)
            feats[ss] = np.stack([cols[n] for n in names], 1)
        print(split, "done", flush=True)
    np.save(BASE / "round2/embed/structure_features.npy", feats)
    (BASE / "round2/embed/structure_feature_names.txt").write_text("\n".join(names) + "\n")
    print(feats.shape, "nonzero rows", int((np.abs(feats).sum(1) > 0).sum()))


if __name__ == "__main__":
    main()
