#!/usr/bin/env python3
"""Round 2 of the ECASP redesign (ECASP_IMPROVEMENT_PLAN_zh.md, items 10-24): train the cell-type deviation part on
frozen round-1 site features, with five-fold cross-validation over the training chromosomes.

Data
  site features   round2/embed/site_features.npy (4 trunk segments x {site, +-50, +-300} x 32 channels)
  labels          round2/usage/counts.npz: reads using the site and reads spanning it, per cell type; each pair is
                  capped at 500 effective reads (counts scaled down proportionally)
  conditions      round2/condition/rbp_expression.npz (346 RBPs, standardized on training cell types)

Model
  deviation(s, c), constrained to sum to zero over the training cell types covered at site s, added to a fixed offset:
  the observed mean over covered training cell types of logit usage at s. Loss: binomial likelihood of the reads.
  designs  interaction: site net u(f) dotted with condition net v(x_c), plus a condition-only offset
           film:        site net h(f); deviation = w . (gamma(x_c) * h + beta(x_c))
           identity:    like interaction, but the condition is a learned embedding of the cell type plus one of its
                        system (no expression); for held-out cell types only the system embedding is available, which
                        makes it the "system identity" comparison of item 23
  condition input for the expression designs: [system RBP vector, cell-type RBP vector minus system RBP vector]
  average part: a separate site net regressing the observed mean logit usage (reported, not used by the main metric)

Main metric (item 21): Pearson correlation between predicted and observed deviations over (site, cell type) pairs
with >= 150 spanning reads, at held-out sites; observed deviation = logit usage minus its mean over the covered
training cell types at that site. Reported for training cell types and for held-out cell types.

Usage: python round2_train.py --design interaction --fold 0 --gpu 0      (fold -1: all training chromosomes)
"""
import argparse
import warnings
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=RuntimeWarning)
BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
R2 = BASE / "round2"
CAP, MIN_EVAL, MIN_MEAN = 500.0, 150, 30
FOLDS = {0: ["chr2", "chr13", "chr20"], 1: ["chr4", "chr12", "chr21", "chrY"], 2: ["chr8", "chr14", "chr17"],
         3: ["chr10", "chr15", "chr19"], 4: ["chr16", "chr18", "chr22", "chrX"]}


EPS = 0.02


def logit_u(R, N):
    """Observed logit usage, clipped to [EPS, 1 - EPS]. Clipping (rather than adding pseudo-counts) keeps constitutive
    sites at the same value whatever the read depth, so depth differences between cell types do not show up as
    deviations."""
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load():
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    R, N = z["site_reads"][:n].T.astype(np.float32), z["span_reads"][:n].T.astype(np.float32)  # [sites, cell types]
    scale = np.minimum(1.0, CAP / np.maximum(N, 1)); Rc, Nc = R * scale, N * scale
    F = np.load(R2 / "embed/site_features.npy").reshape(len(sites), -1).astype(np.float32)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    conds = list(e["conditions"]); z_rbp = e["z"]
    sys_of = ct.system.values
    x_ct = z_rbp[:n]; x_sys = np.stack([z_rbp[conds.index(f"system:{s}")] for s in sys_of])
    X_cond = np.concatenate([x_sys, x_ct - x_sys], 1).astype(np.float32)
    systems = sorted(set(sys_of)); sys_idx = np.array([systems.index(s) for s in sys_of])
    return sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, len(systems)


class SiteNet(nn.Module):
    def __init__(self, d_in, d_out, hidden=256, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_out))

    def forward(self, f):
        return self.net(f)


class Deviation(nn.Module):
    def __init__(self, design, d_site, d_cond, n_ct, n_sys, sys_idx, rank=32, hidden=256, dropout=0.2):
        super().__init__()
        self.design = design
        self.site = SiteNet(d_site, rank, hidden, dropout)
        if design == "offset":  # baseline: one shift per cell type (from its expression), the same at every site
            self.cond = nn.Sequential(nn.Linear(d_cond, 64), nn.ReLU(), nn.Linear(64, 1))
        elif design in ("identity", "system"):
            self.ct_emb = nn.Embedding(n_ct, rank); self.sys_emb = nn.Embedding(n_sys, rank)
            self.ct_off = nn.Embedding(n_ct, 1); self.sys_off = nn.Embedding(n_sys, 1)
            for m in (self.ct_emb, self.sys_emb, self.ct_off, self.sys_off):
                nn.init.normal_(m.weight, std=0.01)
            self.register_buffer("sys_idx", torch.as_tensor(sys_idx))
        else:
            self.cond = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_cond, 128), nn.ReLU(), nn.Linear(128, 2 * rank if design == "film" else rank + 1))
            if design == "film":
                self.w = nn.Linear(rank, 1, bias=False)

    def cond_vectors(self, X_cond, held=None):
        if self.design == "system":  # system identity only: same vector for every cell type of a system
            return self.sys_emb(self.sys_idx), self.sys_off(self.sys_idx)
        if self.design == "identity":
            ids = torch.arange(self.ct_emb.num_embeddings, device=self.sys_idx.device)
            v = self.sys_emb(self.sys_idx) + self.ct_emb(ids)
            b = self.sys_off(self.sys_idx) + self.ct_off(ids)
            if held is not None:  # held-out cell types: system part only
                v = torch.where(held[:, None], self.sys_emb(self.sys_idx), v)
                b = torch.where(held[:, None], self.sys_off(self.sys_idx), b)
            return v, b
        return self.cond(X_cond), None

    def forward(self, f, X_cond, held=None):
        if self.design == "offset":
            return self.cond(X_cond)[:, 0][None, :].expand(f.shape[0], -1)
        h = self.site(f)  # [B, rank]
        v, b = self.cond_vectors(X_cond, held)
        if self.design in ("identity", "system"):
            return h @ v.T + b.T
        if self.design == "interaction":
            return h @ v[:, :-1].T + v[:, -1][None, :]
        gamma, beta = v.chunk(2, -1)  # film
        return (h[:, None, :] * gamma[None] + beta[None]) @ self.w.weight[0]


def centered(d, mask):
    """Subtract, per site, the mean over the cell types in mask (training cell types covered at the site)."""
    m = mask.float()
    return d - (d * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)


def binom_nll(eta, R, N, mask):
    l = R * nn.functional.logsigmoid(eta) + (N - R) * nn.functional.logsigmoid(-eta)
    return -(l * mask).sum() / (N * mask).sum().clamp_min(1)


def evaluate(model, F, X_cond, idx, R, N, offset, train_ct, held_ct, dev, hd_mask=None):
    model.eval()
    with torch.no_grad():
        D = []
        for s in range(0, len(idx), 4096):
            f = torch.as_tensor(F[idx[s:s + 4096]], device=dev)
            D.append(model(f, X_cond, held=torch.as_tensor(held_ct, device=dev)).cpu().numpy())
        D = np.concatenate(D) if D else np.zeros((0, len(train_ct)))
    Ro, No = R[idx], N[idx]
    L = logit_u(Ro, No)
    cov = No >= MIN_EVAL
    covt = cov & train_ct[None, :]
    ok = covt.sum(1) >= 2
    res = {}
    with np.errstate(all="ignore"):
        mo = np.where(covt, L, np.nan); mp = np.where(covt, D, np.nan)
        obs_mean = np.nanmean(mo, 1, keepdims=True); pred_mean = np.nanmean(mp, 1, keepdims=True)
    subsets = [("", np.ones(len(idx), bool))]
    if hd_mask is not None:
        subsets.append(("high_dtu_genes_", hd_mask[idx]))
    for prefix, rows in subsets:
        for name, cols in (("training_cell_types", train_ct), ("held_out_cell_types", held_ct)):
            sel = cov & cols[None, :] & (ok & rows)[:, None]
            a = (L - obs_mean)[sel]; b = (D - pred_mean)[sel]
            res[prefix + name] = {"corr": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None, "pairs": int(sel.sum()),
                                  "sites": int(sel.any(1).sum())}
    return res, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["interaction", "film", "identity", "system", "offset"], required=True)
    ap.add_argument("--inputs", default="embed", choices=["embed", "embed+structure", "structure"],
                    help="site inputs: round-1 trunk features, predicted-structure features, or both")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    if args.inputs != "embed":
        S = np.load(R2 / "embed/structure_features.npy").astype(np.float32)
        F = S if args.inputs == "structure" else np.concatenate([F, S], 1)
    held_ct = ct.held_out.values.astype(bool); train_ct = ~held_ct
    chrom = sites.chrom.values; split = sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    F = (F - mu) / sd
    # fixed offset: observed mean logit usage over training cell types with >= MIN_MEAN spanning reads
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None, :]
    with np.errstate(all="ignore"):
        offset = np.nanmean(np.where(covm, L, np.nan), 1)
    usable = covm.sum(1) >= 2
    # high-difference genes, from training cell types only
    with np.errstate(all="ignore"):
        u = np.where((N >= MIN_EVAL) & train_ct[None, :], R / np.maximum(N, 1), np.nan)
        rng_u = np.nanmax(u, 1) - np.nanmin(u, 1)
    hd_genes = set(sites.gene.values[np.nan_to_num(rng_u) >= 0.2])
    fit_idx = np.nonzero(fit & usable)[0]; val_idx = np.nonzero(val & usable)[0]; ev_idx = np.nonzero(ev)[0]
    hd = np.isin(sites.gene.values[fit_idx], list(hd_genes))
    pool_hd, pool_all = fit_idx[hd], fit_idx
    print(f"design {args.design} fold {args.fold}: fit sites {len(fit_idx)} (in high-difference genes {hd.sum()}), "
          f"validation {len(val_idx)}, evaluation {len(ev_idx)}", flush=True)

    X_cond = torch.as_tensor(X_cond_np, device=dev)
    model = Deviation(args.design, F.shape[1], X_cond_np.shape[1], len(ct), n_sys, sys_idx, args.rank, args.hidden, args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    train_mask_ct = T(train_ct)

    def batch_loss(idx):
        f = T(F[idx]); r = T(Rc[idx]); nn_ = T(Nc[idx]); off = T(offset[idx].astype(np.float32))
        cov = (nn_ > 0) & train_mask_ct[None, :] & T(covm[idx])
        d = centered(model(f, X_cond), T(covm[idx]))
        return binom_nll(off[:, None] + d, r, nn_, cov.float())

    best, best_state, bad = -np.inf, None, 0  # epochs chosen by the main metric on the validation chromosomes
    steps = max(1, len(fit_idx) // args.batch)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for _ in range(steps):
            idx = np.concatenate([rng.choice(pool_hd, args.batch // 2), rng.choice(pool_all, args.batch // 2)])
            loss = batch_loss(idx)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([batch_loss(val_idx[s:s + 4096]).item() for s in range(0, len(val_idx), 4096)]))
        vres, _ = evaluate(model, F, X_cond, val_idx, R, N, offset, train_ct, held_ct, dev)
        vc = vres["training_cell_types"]["corr"]
        print(f"  epoch {ep + 1}: validation loss {vl:.5f}, validation deviation correlation {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc > best + 1e-4:
            best, bad = vc, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; best_ep = ep + 1
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    hd_all = np.isin(sites.gene.values, list(hd_genes))
    res, D = evaluate(model, F, X_cond, ev_idx, R, N, offset, train_ct, held_ct, dev, hd_mask=hd_all)
    out = dict(design=args.design, inputs=args.inputs, fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best, **res)
    od = R2 / "runs"; od.mkdir(exist_ok=True)
    name = f"{args.design}_{args.inputs}_fold{args.fold}_seed{args.seed}{args.tag}"
    (od / f"{name}.json").write_text(json.dumps(out, indent=1))
    np.save(od / f"{name}_pred.npy", D.astype(np.float16)); np.save(od / f"{name}_idx.npy", ev_idx)
    torch.save(best_state, od / f"{name}.pt")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
