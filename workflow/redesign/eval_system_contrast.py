#!/usr/bin/env python3
"""System-contrast evaluation on junction-read labels: for each held-out-chromosome site (CV fold predictions), the
observed difference in usage between a system's training cell types and non-neural training cell types (reads pooled
per group, logit scale), and the predicted difference (mean centred predicted deviation over the same cell types).
Reports the Spearman correlation over sites with >= MIN pooled reads in both groups, and the sign agreement among
sites with a large observed difference (|usage difference| >= 0.1). Runs are given as patterns over folds.
Usage: python eval_system_contrast.py --system neuron --runs 'film_embed_fold?_seed1_rl' ...
"""
import argparse, glob, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"); EPS = 0.02


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--system", default="neuron"); ap.add_argument("--labels", default="usage_reads")
    ap.add_argument("--min", type=float, default=100); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--pred-key", default="_pred.npy")
    args = ap.parse_args()
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    train = ~ct.held_out.values; sysn = ct.system.values
    grp = (sysn == args.system) & train
    ref = ~np.isin(sysn, ["neuron", "neural progenitor", "sensory neuron", "schwann"]) & train if args.system in ("neuron", "neural progenitor", "sensory neuron", "schwann") else (sysn != args.system) & train
    z = np.load(R2 / args.labels / "counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    rg, ng, rr, nr = R[:, grp].sum(1), N[:, grp].sum(1), R[:, ref].sum(1), N[:, ref].sum(1)
    ug, ur = rg / np.maximum(ng, 1), rr / np.maximum(nr, 1)
    lgt = lambda u: np.log(np.clip(u, EPS, 1 - EPS) / (1 - np.clip(u, EPS, 1 - EPS)))  # noqa: E731
    obs = lgt(ug) - lgt(ur); ok_cov = (ng >= args.min) & (nr >= args.min)
    for pat in args.runs:
        P = np.full((len(sites), n), np.nan)
        files = sorted(glob.glob(str(R2 / "runs" / f"{pat}{args.pred_key}")))
        cnt = np.zeros(len(sites))
        for f in files:
            idx = np.load(f.replace(args.pred_key, "_idx.npy")); D = np.load(f).astype(float)
            P[idx] = np.where(np.isnan(P[idx]), 0, P[idx]) + D; cnt[idx] += 1
        P = P / np.maximum(cnt, 1)[:, None]
        Pc = P - np.nanmean(P[:, train], 1, keepdims=True)
        pred = Pc[:, grp].mean(1) - Pc[:, ref].mean(1)
        m = ok_cov & np.isfinite(pred)
        big = m & (np.abs(ug - ur) >= 0.1)
        rho = spearmanr(obs[m], pred[m])[0]
        agree = float(np.mean(np.sign(obs[big]) == np.sign(pred[big])))
        top = m & (np.abs(ug - ur) >= 0.2)
        print(f"{pat:42s} files={len(files)} sites={int(m.sum())} spearman={rho:+.3f} | |du|>=0.1: n={int(big.sum())} sign agreement={agree:.3f} | |du|>=0.2: n={int(top.sum())} sign agreement={float(np.mean(np.sign(obs[top]) == np.sign(pred[top]))):.3f}")


if __name__ == "__main__":
    main()
