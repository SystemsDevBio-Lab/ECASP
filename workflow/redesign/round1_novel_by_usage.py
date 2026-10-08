#!/usr/bin/env python3
"""Are novel long-read sites recognised better when they are used more? (round 1 follow-up)

Test-chromosome sites of round2/usage/sites.tsv are split into GENCODE sites (labelled in the control datasets)
and novel sites (labelled only in the treatment datasets). For the control, treatment and original reference models,
the probability of each site's own class at the site is compared with 0.5, and the fraction recognised is reported
by site-local usage pooled over the 145 cell types, and by the highest usage in any cell type with >= 150 spanning
reads.
Usage: python round1_novel_by_usage.py --gpu 0
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from eval_round1 import load_model, gene_rows, SL, BASE, REF_MODEL


@torch.no_grad()
def score(model, rows, off, gi, cls, dev, batch=24):
    out = np.full(len(off), np.nan, np.float32)
    win_gene = np.concatenate([[g] * r["n_windows"] for g, r in enumerate(rows)])
    win_j = np.concatenate([np.arange(r["n_windows"]) for r in rows])
    key = gi * 10 ** 6 + off // SL; order = np.argsort(key); ks = key[order]
    w = 0
    with h5py.File(BASE / "datasets/treatment/dataset_test.h5", "r") as f:
        for i in range(len(f.keys()) // 2):
            X = f[f"X{i}"][:]
            for s0 in range(0, len(X), batch):
                x = torch.tensor(X[s0:s0 + batch].transpose(0, 2, 1), dtype=torch.float32, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = torch.softmax(model(x).float(), 1).cpu().numpy()
                for k in range(x.shape[0]):
                    g, j = win_gene[w + s0 + k], win_j[w + s0 + k]
                    a, b = np.searchsorted(ks, g * 10 ** 6 + j), np.searchsorted(ks, g * 10 ** 6 + j, side="right")
                    idx = order[a:b]
                    out[idx] = p[k, cls[idx], off[idx] - j * SL]
            w += len(X)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"; torch.cuda.set_device(dev)
    sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
    z = np.load(BASE / "round2/usage/counts.npz", allow_pickle=True)
    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t"); n = len(ct)
    R, N = z["site_reads"][:n], z["span_reads"][:n]
    t = sites.index[sites.split == "test"].values
    rows = gene_rows(BASE / "datasets/treatment/datafile_test.h5"); gidx = {r["name"]: i for i, r in enumerate(rows)}
    ctrl = gene_rows(BASE / "datasets/control/datafile_test.h5")
    gi = np.array([gidx[g] for g in sites.gene.values[t]])
    pos = sites.pos.values[t]
    off = np.array([p - rows[g]["start"] if rows[g]["strand"] == "+" else rows[g]["end"] - p for g, p in zip(gi, pos)])
    cls = np.where(sites.type.values[t] == "donor", 2, 1)
    in_ctrl = np.array([ctrl[g]["lab"][o] == c for g, o, c in zip(gi, off, cls)])
    pooled = R[:, t].sum(0) / np.maximum(N[:, t].sum(0), 1)
    with np.errstate(all="ignore"):
        u = np.where(N[:, t] >= 150, R[:, t] / N[:, t], np.nan)
    maxu = np.nanmax(np.where(np.isnan(u), -1, u), 0); maxu[maxu < 0] = np.nan
    names = ["control", "treatment", "original_reference"]
    paths = [BASE / f"models/SpliceAI_round1_{a}_10000_seed1_rs1/seed1/models/model_best.pt" for a in ("control", "treatment")] + [REF_MODEL]
    probs = {nm: score(load_model(p, dev), rows, off, gi, cls, dev) for nm, p in zip(names, paths)}
    res = {}
    bins = [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]
    for grp, mask in (("novel", ~in_ctrl), ("gencode", in_ctrl)):
        for label, val in (("pooled_usage", pooled), ("max_cell_type_usage_150reads", maxu)):
            for lo, hi in bins:
                k = mask & (val >= lo) & (val < hi)
                if k.sum() == 0:
                    continue
                res.setdefault(grp, {}).setdefault(label, {})[f"{lo}-{min(hi, 1)}"] = {
                    "n": int(k.sum()), **{nm: float((probs[nm][k] >= 0.5).mean()) for nm in names}}
    (BASE / "results").mkdir(exist_ok=True)
    (BASE / "results/round1_novel_by_usage.json").write_text(json.dumps(res, indent=1))
    for grp, d in res.items():
        for label, b in d.items():
            print(f"== {grp} by {label}")
            for k, v in b.items():
                print(f"   {k:10s} n={v['n']:6d}  " + "  ".join(f"{nm} {v[nm]:.3f}" for nm in names))


if __name__ == "__main__":
    main()
