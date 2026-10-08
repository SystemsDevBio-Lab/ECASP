#!/usr/bin/env python3
"""Sequence-only gene context for the deviation part. The context of a gene is the set of splice sites PREDICTED from
sequence by the frozen round-1 model (probability >= 0.3; at most 256 per gene, highest probability first), not the
annotated sites, so no annotation enters the inputs. The context sites exchange information through a transformer;
each labelled target site only reads the context (cross-attention) and never sees the other labelled sites. A two-layer transformer runs over the sites of each gene (ordered along the gene, with relative position and
site type), and the FiLM deviation part reads each site's contextual representation. Loss, site sampling, offsets,
CV folds and evaluation follow round2_train.py (read-weighted squared error on observed logit deviations,
alternative sites only).
Usage: python round2_gene.py --fold 0 --seed 1 --gpu 0
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, centered, logit_u, FOLDS, R2, EPS, MIN_EVAL, MIN_MEAN  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
MAX_SITES = 256


class GeneFiLM(nn.Module):
    def __init__(self, d_in, d_ctx, d_cond, d=96, rank=32, layers=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in + 2, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, d))
        self.ctx_in = nn.Sequential(nn.Linear(d_ctx, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, d))
        enc = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.cross = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.out = nn.Sequential(nn.Linear(2 * d, 128), nn.ReLU(), nn.Linear(128, rank))
        self.cond = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_cond, 128), nn.ReLU(), nn.Linear(128, 2 * rank))
        self.w = nn.Linear(rank, 1, bias=False)

    def forward(self, x, pad, X_cond, cx, cpad):
        """x [G, S, d_in+2] targets, pad [G, S]; cx [G, P, d_ctx] predicted-site context, cpad [G, P] -> [G, S, C]"""
        e = self.inp(x)
        c = self.tf(self.ctx_in(cx), src_key_padding_mask=cpad)
        a, _ = self.cross(e, c, c, key_padding_mask=cpad)
        h = self.out(torch.cat([e, a], -1))
        gamma, beta = self.cond(X_cond).chunk(2, -1)
        return (h[:, :, None, :] * gamma[None, None] + beta[None, None]) @ self.w.weight[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--genes-per-batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2); ap.add_argument("--d", type=int, default=96); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--max-sites", type=int, default=256); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    S_ = np.load(R2 / "embed/structure_features.npy").astype(np.float32)
    F = np.concatenate([F, S_], 1)
    train_ct = ~ct.held_out.values; held_ct = ~train_ct
    chrom, split = sites.chrom.values, sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6; F = (F - mu) / sd
    # per-gene site lists ordered along the transcript, with relative position and site type as extra inputs
    names = [l.strip() for l in open(R2 / "embed/structure_feature_names.txt") if l.strip()]
    relpos = S_[:, names.index("rel_position")]
    typ = (sites.type.values == "donor").astype(np.float32)
    F = np.concatenate([F, relpos[:, None], typ[:, None]], 1).astype(np.float32)
    pz_ = np.load(R2 / "embed/pred_sites.npz", allow_pickle=True); pz = {k: pz_[k] for k in pz_.files}  # load once
    PF = np.load(R2 / "embed/pred_features.npy").astype(np.float32)
    PF = (PF - mu[:PF.shape[1]]) / sd[:PF.shape[1]]
    PX = np.concatenate([PF, (pz["type"] == "donor").astype(np.float32)[:, None], pz["relpos"].astype(np.float32)[:, None],
                         pz["prob"].astype(np.float32)[:, None]], 1).astype(np.float32)
    import pandas as pd_
    dfp = pd_.DataFrame({"g": pz["gene_name"], "p": pz["prob"], "r": pz["relpos"], "i": np.arange(len(pz["prob"]))})
    dfp = dfp.sort_values("p", ascending=False).groupby("g", sort=False).head(256).sort_values(["g", "r"])
    ctx = {g: grp.i.values for g, grp in dfp.groupby("g", sort=False)}
    genes = {}
    for i, g in enumerate(sites.gene.values):
        genes.setdefault(g, []).append(i)
    genes = {g: np.array(sorted(ix, key=lambda i: relpos[i]))[:args.max_sites] for g, ix in genes.items()}
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); usable = covm.sum(1) >= 2
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    target = fit & usable & alt
    obs_dev = np.nan_to_num(L - offset[:, None]).astype(np.float32)
    w_all = (covm & (Nc > 0)).astype(np.float32) * (Nc / (Nc + 50.0))
    u = np.where((N >= MIN_EVAL) & train_ct[None], R / np.maximum(N, 1), np.nan)
    hd_genes = set(sites.gene.values[np.nan_to_num(np.nanmax(u, 1) - np.nanmin(u, 1)) >= 0.2])
    fit_genes = [g for g, ix in genes.items() if target[ix].any()]
    val_genes = [g for g, ix in genes.items() if (val & usable)[ix].any()]
    ev_genes = [g for g, ix in genes.items() if ev[ix].any()]
    fit_hd = [g for g in fit_genes if g in hd_genes]
    print(f"fold {args.fold}: fit genes {len(fit_genes)} (high-DTU {len(fit_hd)}), val genes {len(val_genes)}, eval genes {len(ev_genes)}", flush=True)
    model = GeneFiLM(F.shape[1] - 2, PX.shape[1], X_cond_np.shape[1], d=args.d, layers=args.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    X_cond = torch.as_tensor(X_cond_np, device=dev); T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731

    def pack(glist):
        m = max(len(genes[g]) for g in glist); mc = max(max(len(ctx.get(g, [])) for g in glist), 1)
        x = np.zeros((len(glist), m, F.shape[1]), np.float32); pad = np.ones((len(glist), m), bool); ix = np.full((len(glist), m), -1)
        cx = np.zeros((len(glist), mc, PX.shape[1]), np.float32); cpad = np.ones((len(glist), mc), bool)
        for k, g in enumerate(glist):
            j = genes[g]; x[k, :len(j)] = F[j]; pad[k, :len(j)] = False; ix[k, :len(j)] = j
            c = ctx.get(g, np.zeros(0, int))
            if len(c):
                cx[k, :len(c)] = PX[c]; cpad[k, :len(c)] = False
            else:
                cpad[k, 0] = False  # one empty context token so attention is defined
        return T(x), T(pad), ix, T(cx), T(cpad)

    def predict(glist):
        model.eval(); out = {}
        with torch.no_grad():
            for s in range(0, len(glist), 64):
                x, pad, ix, cx, cpad = pack(glist[s:s + 64]); D = model(x, pad, X_cond, cx, cpad).cpu().numpy()
                for k in range(len(ix)):
                    for p_, i in enumerate(ix[k]):
                        if i >= 0:
                            out[i] = D[k, p_]
        return out

    def metric(pred, idx, rows=None):
        idx = np.array([i for i in idx if i in pred]); D = np.stack([pred[i] for i in idx])
        Lo, No = L[idx], N[idx]; cov = No >= MIN_EVAL; covt = cov & train_ct[None]; ok = covt.sum(1) >= 2
        if rows is not None:
            ok &= rows[idx]
        om = np.nanmean(np.where(covt, Lo, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
        res = {}
        for nm, cols in (("training_cell_types", train_ct), ("held_out_cell_types", held_ct)):
            sel = cov & cols[None] & ok[:, None]
            res[nm] = {"corr": float(np.corrcoef((Lo - om)[sel], (D - pm)[sel])[0, 1]), "pairs": int(sel.sum())}
        return res, idx, D

    best, bad, state, best_ep = -np.inf, 0, None, 0
    steps = max(1, len(fit_genes) // args.genes_per_batch); t0 = time.time()
    val_idx = np.nonzero(val & usable)[0]
    for ep in range(args.epochs):
        model.train()
        for _ in range(steps):
            gl = list(rng.choice(fit_hd, args.genes_per_batch // 2)) + list(rng.choice(fit_genes, args.genes_per_batch // 2))
            x, pad, ix, cx, cpad = pack(gl)
            D = model(x, pad, X_cond, cx, cpad)  # [G, S, C]
            ixf = np.where(ix >= 0, ix, 0)
            tmask = T(target[ixf] & (ix >= 0))
            cm = T(covm[ixf]); d = centered(D.reshape(-1, D.shape[-1]), cm.reshape(-1, cm.shape[-1])).reshape(D.shape)
            w = T(w_all[ixf]) * tmask[..., None]
            loss = ((d - T(obs_dev[ixf])) ** 2 * w).sum() / w.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
        vc = metric(predict(val_genes), val_idx)[0]["training_cell_types"]["corr"]
        print(f"  epoch {ep + 1}: validation deviation correlation {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc > best + 1e-4:
            best, bad, best_ep = vc, 0, ep + 1; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(state)
    pr = predict(ev_genes); ev_idx = np.nonzero(ev)[0]
    res, idx, D = metric(pr, ev_idx)
    hd_all = np.isin(sites.gene.values, list(hd_genes))
    for k, v in metric(pr, ev_idx, hd_all)[0].items():
        res["high_dtu_genes_" + k] = v
    name = f"film_genepred_fold{args.fold}_seed{args.seed}{args.tag}"
    out = dict(design="film", inputs="genepred", fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best, **res)
    (R2 / "runs" / f"{name}.json").write_text(json.dumps(out, indent=1))
    np.save(R2 / "runs" / f"{name}_pred.npy", D.astype(np.float16)); np.save(R2 / "runs" / f"{name}_idx.npy", idx)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
