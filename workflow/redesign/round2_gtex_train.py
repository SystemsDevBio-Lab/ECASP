#!/usr/bin/env python3
"""Tissue-specific splicing from GTEx, transferred to embryo cell types.

Data
  GTEx v8: site usage per tissue from junction reads (round2/gtex/gtex_counts.npz: reads of junctions using the site,
           and those plus reads of junctions whose intron contains the site), 54 tissues; condition = RBP log TPM
           standardized across tissues (356 RBPs).
  embryo:  junction-read labels (round2/usage_reads), 145 cell types; condition = cell-type RBP z-scores (356 RBPs,
           standardized over training cell types). Both conditions describe a sample by the same 356 RBPs, so one
           condition network can serve both.
Model: FiLM deviation part on the frozen round-1 site features (as round2_train.py, design film), condition input of
356 RBPs. Targets: clipped logit usage minus its mean over covered samples (>= 30 reads), alternative sites only,
read-weighted squared error (reads capped at 500).
--train-on gtex | embryo | both (both: alternating batches, shared site net and condition net).
Evaluation on the fold's held-out chromosomes: GTEx (all tissues, pairs >= 150 reads) and embryo (training and
held-out cell types, pairs >= 150 and >= 50 spanning junction reads), centred correlations on the logit and usage
scales. Epochs are chosen by the embryo validation chromosomes when embryo is in training, else by GTEx validation.
Usage: python round2_gtex_train.py --train-on gtex --fold 0 --seed 1 --gpu 0
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, centered, FOLDS, R2, CAP, EPS  # noqa: E402

warnings.filterwarnings("ignore")


def lg(R, N):
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


class Dataset:
    def __init__(self, R, N, X, train_cols, fit, val, ev):
        self.R, self.N, self.X = R, N, X
        self.L = lg(R, N); self.train_cols = train_cols
        self.covm = (N >= 30) & train_cols[None]
        self.offset = np.nanmean(np.where(self.covm, self.L, np.nan), 1)
        pooled = (R * train_cols[None]).sum(1) / np.maximum((N * train_cols[None]).sum(1), 1)
        self.alt = (pooled >= EPS) & (pooled <= 1 - EPS)
        usable = self.covm.sum(1) >= 2
        self.fit_idx = np.nonzero(fit & usable & self.alt)[0]
        self.val_idx = np.nonzero(val & usable)[0]; self.ev_idx = np.nonzero(ev)[0]
        Nc = N * np.minimum(1.0, CAP / np.maximum(N, 1))
        self.w = (self.covm & (Nc > 0)) * (Nc / (Nc + 50.0))
        self.target = np.nan_to_num(self.L - self.offset[:, None]).astype(np.float32)


def predict(model, F, X, idx, dev):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(idx), 4096):
            out.append(model(torch.as_tensor(F[idx[s:s + 4096]], device=dev), X).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, X.shape[0]))


def score(ds, D, idx, cols, MIN):
    R, N, L = ds.R[idx], ds.N[idx], ds.L[idx]
    cov = N >= MIN; covt = cov & ds.train_cols[None]; ok = covt.sum(1) >= 2
    om = np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
    U = R / np.maximum(N, 1); ou = U - np.nanmean(np.where(covt, U, np.nan), 1, keepdims=True)
    Dc = D - pm; Pu = 1 / (1 + np.exp(-(ds.offset[idx][:, None] + Dc))); pu = Pu - np.nanmean(np.where(covt, Pu, np.nan), 1, keepdims=True)
    sel = cov & cols[None] & ok[:, None] & np.isfinite(ds.offset[idx])[:, None]
    if sel.sum() < 3:
        return {"corr": None, "corr_usage_scale": None, "pairs": int(sel.sum())}
    return {"corr": float(np.corrcoef((L - om)[sel], Dc[sel])[0, 1]), "corr_usage_scale": float(np.corrcoef(ou[sel], pu[sel])[0, 1]), "pairs": int(sel.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-on", choices=["gtex", "embryo", "both"], required=True)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); dev = f"cuda:{args.gpu}"
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    chrom, split = sites.chrom.values, sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    F = np.load(R2 / "embed/site_features.npy").reshape(len(sites), -1).astype(np.float32)
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6; F = ((F - mu) / sd).astype(np.float32)
    g = np.load(R2 / "gtex/gtex_counts.npz", allow_pickle=True)
    gtex = Dataset(g["site_reads"].T.astype(np.float32), g["span_reads"].T.astype(np.float32), g["rbp_z"].astype(np.float32),
                   np.ones(len(g["tissues"]), bool), fit, val, ev)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    z = np.load(R2 / "usage_reads/counts.npz", allow_pickle=True)
    train_ct = ~ct.held_out.values
    emb = Dataset(z["site_reads"][:n].T.astype(np.float32), z["span_reads"][:n].T.astype(np.float32), e["z"][:n].astype(np.float32),
                  train_ct, fit, val, ev)
    print(f"fold {args.fold}: GTEx fit sites {len(gtex.fit_idx)}, embryo fit sites {len(emb.fit_idx)}", flush=True)
    model = Deviation("film", F.shape[1], 356, n, 15, np.zeros(n, int)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    Xg, Xe = T(gtex.X), T(emb.X)

    def batch_loss(ds, X):
        idx = rng.choice(ds.fit_idx, args.batch)
        d = centered(model(T(F[idx]), X), T(ds.covm[idx]))
        w = T(ds.w[idx].astype(np.float32))
        return ((d - T(ds.target[idx])) ** 2 * w).sum() / w.sum().clamp_min(1)

    sel_ds, sel_X = (emb, Xe) if args.train_on in ("embryo", "both") else (gtex, Xg)
    best, bad, state, best_ep = -np.inf, 0, None, 0; t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for _ in range(args.steps_per_epoch):
            if args.train_on == "gtex":
                loss = batch_loss(gtex, Xg)
            elif args.train_on == "embryo":
                loss = batch_loss(emb, Xe)
            else:
                loss = batch_loss(gtex, Xg) + batch_loss(emb, Xe)
            opt.zero_grad(); loss.backward(); opt.step()
        Dv = predict(model, F, sel_X, sel_ds.val_idx, dev)
        vc = score(sel_ds, Dv, sel_ds.val_idx, sel_ds.train_cols, 150)["corr"]
        print(f"  epoch {ep + 1}: validation corr {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc is not None and vc > best + 1e-4:
            best, bad, best_ep = vc, 0, ep + 1; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(state)
    res = dict(train_on=args.train_on, fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best)
    Dg = predict(model, F, Xg, gtex.ev_idx, dev)
    res["gtex"] = score(gtex, Dg, gtex.ev_idx, gtex.train_cols, 150)
    De = predict(model, F, Xe, emb.ev_idx, dev)
    for MIN in (150, 50):
        res[f"embryo_training_cell_types_min{MIN}"] = score(emb, De, emb.ev_idx, train_ct, MIN)
        res[f"embryo_held_out_cell_types_min{MIN}"] = score(emb, De, emb.ev_idx, ~train_ct, MIN)
    name = f"gtexfilm_{args.train_on}_fold{args.fold}_seed{args.seed}{args.tag}"
    (R2 / "runs" / f"{name}.json").write_text(json.dumps(res, indent=1))
    np.save(R2 / "runs" / f"{name}_pred_embryo.npy", De.astype(np.float16)); np.save(R2 / "runs" / f"{name}_idx.npy", emb.ev_idx)
    np.save(R2 / "runs" / f"{name}_pred_gtex.npy", Dg.astype(np.float16))
    torch.save(state, R2 / "runs" / f"{name}.pt")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
