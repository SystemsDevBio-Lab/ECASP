#!/usr/bin/env python3
"""Score saved round-2 predictions (runs/<name>_pred.npy, _idx.npy) against a chosen label set, with the main metric
of round2_train.evaluate (centred logit deviations, pairs with >= MIN spanning reads; also on the usage scale).
Lets models trained on one label set be compared with models trained on another on the same truth.
Usage: python eval_on_labels.py --labels usage_reads --min-eval 150 --runs 'film_embed_fold?_seed1_v2' 'film_embed_fold?_seed1_rl'
"""
import argparse, glob, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
EPS = 0.02


def lg(r, n):
    p = np.clip(r / np.maximum(n, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", default="usage_reads"); ap.add_argument("--min-eval", type=float, default=150)
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--alt-only", action="store_true"); args = ap.parse_args()
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct); train = ~ct.held_out.values; held = ~train
    z = np.load(R2 / args.labels / "counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    L_all = lg(R, N); covm = (N >= 30) & train[None]
    offset = np.nanmean(np.where(covm, L_all, np.nan), 1)
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1); alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    out = {}
    for pat in args.runs:
        per = []
        for f in sorted(glob.glob(str(R2 / "runs" / f"{pat}_pred.npy"))):
            idx = np.load(f.replace("_pred.npy", "_idx.npy")); D = np.load(f).astype(np.float64)
            Ro, No, L = R[idx], N[idx], L_all[idx]
            cov = No >= args.min_eval; covt = cov & train[None]; ok = covt.sum(1) >= 2
            if args.alt_only:
                ok &= alt[idx]
            om = np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
            Uo = Ro / np.maximum(No, 1); obs_u = Uo - np.nanmean(np.where(covt, Uo, np.nan), 1, keepdims=True)
            Dc = D - pm; Pu = 1 / (1 + np.exp(-(offset[idx][:, None] + Dc))); pred_u = Pu - np.nanmean(np.where(covt, Pu, np.nan), 1, keepdims=True)
            res = {"run": Path(f).name.replace("_pred.npy", "")}
            for nm, cols in (("training", train), ("held_out", held)):
                sel = cov & cols[None] & ok[:, None] & np.isfinite(offset[idx])[:, None]
                res[nm] = float(np.corrcoef((L - om)[sel], Dc[sel])[0, 1]); res[nm + "_usage"] = float(np.corrcoef(obs_u[sel], pred_u[sel])[0, 1]); res[nm + "_pairs"] = int(sel.sum())
            per.append(res)
        if per:
            out[pat] = {"mean": {k: float(np.mean([p[k] for p in per])) for k in per[0] if k != "run"}, "per_run": per}
            m = out[pat]["mean"]
            print(f"{pat:45s} n={len(per)}  training {m['training']:.4f} (usage {m['training_usage']:.4f})  held-out {m['held_out']:.4f} (usage {m['held_out_usage']:.4f})  pairs/run {m['training_pairs']:.0f}")
    return out


if __name__ == "__main__":
    main()
