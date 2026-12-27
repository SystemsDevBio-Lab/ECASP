#!/usr/bin/env python3
"""Round-2 deviation part trained on junction-read labels with a binomial likelihood.

Why: junction-read labels count only reads that inform a splice decision, so most (site, cell type) pairs have few
reads. A squared error on clipped logits needs >= 30 reads per pair and keeps 17.6k fit sites on fold 0; a binomial
likelihood uses every read (59.5k fit sites, 3.4M pairs on fold 0).

Offset: logit of the site's pooled usage over training cell types (all reads), fixed. Deviation: FiLM part on the
frozen round-1 site features; condition = 356 RBP z-scores of the sample (cell type, system, or GTEx tissue), so one
condition network serves all three. The deviation is centred per site by its read-weighted mean over the training
cell types with reads, so offset + deviation keeps the pooled usage. Loss: binomial log-likelihood of reads using the
site among informative reads (capped at 500 per pair), per batch normalised by reads.
Options: --systems (add the 15 systems' pooled reads as extra samples), --gtex W (add GTEx tissues, loss weight W).
Fit sites: training-split alternative sites (pooled usage 0.02-0.98) with >= 2 training cell types having reads.
Epochs are chosen by the main metric (centred logit deviations, pairs >= 50 reads) on validation chromosomes.
Evaluation on the fold's held-out chromosomes: main metric at >= 150 and >= 50 reads, training and held-out cell types.
Usage: python round2_rl_train.py --fold 0 --seed 1 --gpu 0 [--systems] [--gtex 0.5]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import contextlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS, R2, CAP, EPS  # noqa: E402

warnings.filterwarnings("ignore")


def lg(R, N):
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


def score(R, N, D, offset, train_cols, cols, MIN):
    L = lg(R, N); cov = N >= MIN; covt = cov & train_cols[None]; ok = covt.sum(1) >= 2
    om = np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
    U = R / np.maximum(N, 1); ou = U - np.nanmean(np.where(covt, U, np.nan), 1, keepdims=True)
    Dc = D - pm; Pu = 1 / (1 + np.exp(-(offset[:, None] + Dc))); pu = Pu - np.nanmean(np.where(covt, Pu, np.nan), 1, keepdims=True)
    sel = cov & cols[None] & ok[:, None]
    if sel.sum() < 3:
        return {"corr": None, "corr_usage_scale": None, "pairs": int(sel.sum())}
    return {"corr": float(np.corrcoef((L - om)[sel], Dc[sel])[0, 1]), "corr_usage_scale": float(np.corrcoef(ou[sel], pu[sel])[0, 1]), "pairs": int(sel.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--design", default="film", choices=["film", "offset"], help="offset: one shift per sample from its RBP vector, no site input")
    ap.add_argument("--systems", action="store_true"); ap.add_argument("--gtex", type=float, default=0.0)
    ap.add_argument("--systems-only", action="store_true",
                    help="train on the 15 developmental systems only (reads of all cells of each system pooled); no cell-type conditions")
    ap.add_argument("--condition", default="rbp_expression.npz",
                    help="condition file in round2/condition; any file other than the default is standardized (log_cpm) over the training samples of this run")
    ap.add_argument("--clip-z", type=float, default=0.0, help="with a custom --condition: clip standardized inputs to +-this value (0 = no clipping)")
    ap.add_argument("--holdout-system", default="", help="with --systems-only: leave this system out of training, centring, offset and epoch selection")
    ap.add_argument("--anchors", type=float, default=0.0, help="weight of the RBP knockdown anchor loss (kd_anchors.py)")
    ap.add_argument("--extra-anchors", nargs="*", default=[], help="extra anchor sets in round2/kd_anchors/: <name> loads <name>_anchors.npz and <name>_experiments.tsv")
    ap.add_argument("--anchor-mode", default="corr", choices=["mse", "corr"],
                    help="mse: match measured changes; corr: match their pattern across sites within each experiment (scale-free)")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--rank", type=int, default=32); ap.add_argument("--hidden", type=int, default=256)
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
    z = np.load(R2 / "usage_reads/counts.npz", allow_pickle=True)
    R, N = z["site_reads"].T.astype(np.float32), z["span_reads"].T.astype(np.float32)  # [sites, 160]
    e = np.load(R2 / "condition" / args.condition, allow_pickle=True); Z = e["z"].astype(np.float32)  # [160, genes]
    custom = args.condition != "rbp_expression.npz"
    SYSN = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
            "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
    trsys = np.ones(15, bool)
    if args.holdout_system:
        assert args.systems_only, "--holdout-system needs --systems-only"
        trsys[SYSN.index(args.holdout_system)] = False
    train_ct = ~ct.held_out.values
    Rt, Nt = R[:, :n], N[:, :n]
    if args.systems_only:
        # the 15 systems (all cells of each system) are the only conditions: the offset is the pooled usage over them
        Rsy, Nsy = R[:, n:n + 15][:, trsys], N[:, n:n + 15][:, trsys]  # training systems only
        pooled = Rsy.sum(1) / np.maximum(Nsy.sum(1), 1)
        has = (Nsy > 0).sum(1) >= 2
    else:
        pooled = (Rt * train_ct).sum(1) / np.maximum((Nt * train_ct).sum(1), 1)
        has = ((Nt > 0) & train_ct).sum(1) >= 2
    offset = np.log(np.clip(pooled, EPS, 1 - EPS) / (1 - np.clip(pooled, EPS, 1 - EPS))).astype(np.float32)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    fit_idx = np.nonzero(fit & alt & has)[0]
    # samples used in training: training cell types (+ systems), or the systems only
    if args.systems_only:
        cols = [n + k for k in range(15) if trsys[k]]
    else:
        cols = list(np.nonzero(train_ct)[0]) + (list(range(n, n + 15)) if args.systems else [])
    if custom:  # standardize over this run's training samples
        lc = e["log_cpm"].astype(np.float32); mu_c, sd_c = lc[cols].mean(0), lc[cols].std(0); sd_c[sd_c < 1e-6] = 1.0
        Z = ((lc - mu_c) / sd_c).astype(np.float32)
        if args.clip_z > 0:
            Z = np.clip(Z, -args.clip_z, args.clip_z)
    Xs = Z[cols]; Rs, Ns = R[:, cols], N[:, cols]
    centre_mask = np.zeros(len(cols), bool)
    if args.systems_only:
        centre_mask[:] = True  # centre over the 15 systems
    else:
        centre_mask[:int(train_ct.sum())] = True  # centre over training cell types
    scale = np.minimum(1.0, CAP / np.maximum(Ns, 1)); Rs_c, Ns_c = Rs * scale, Ns * scale
    if args.gtex > 0:
        g = np.load(R2 / "gtex/gtex_counts.npz", allow_pickle=True)
        GR, GN = g["site_reads"].T.astype(np.float32), g["span_reads"].T.astype(np.float32)
        gs = np.minimum(1.0, CAP / np.maximum(GN, 1)); GRc, GNc = GR * gs, GN * gs
        gpool = GR.sum(1) / np.maximum(GN.sum(1), 1)
        goff = np.log(np.clip(gpool, EPS, 1 - EPS) / (1 - np.clip(gpool, EPS, 1 - EPS))).astype(np.float32)
        g_fit = np.nonzero(fit & (gpool >= EPS) & (gpool <= 1 - EPS) & ((GN > 0).sum(1) >= 2))[0]
        Xg = torch.as_tensor(g["rbp_z"].astype(np.float32), device=dev)
    print(f"fold {args.fold}: fit sites {len(fit_idx)}, samples {len(cols)}" + (f", GTEx fit sites {len(g_fit)}" if args.gtex > 0 else ""), flush=True)
    model = Deviation(args.design, F.shape[1], Z.shape[1], n, 15, np.zeros(n, int), args.rank, args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    X = T(Xs); cm = T(centre_mask)
    Zt = T(Z[:n])
    if True:  # anchors are loaded for the held-out evaluation even when the model is not trained on them
        az = np.load(R2 / "kd_anchors/anchors.npz"); kx = pd.read_csv(R2 / "kd_anchors/experiments.tsv", sep="\t")
        a_exp, a_site, a_obs, a_sig, a_wt = az["exp"], az["site"], az["dlogit"], az["significant"], az["weight"]
        for nm in args.extra_anchors:  # appended with experiment indices shifted
            ez = np.load(R2 / f"kd_anchors/{nm}_anchors.npz"); ex_ = pd.read_csv(R2 / f"kd_anchors/{nm}_experiments.tsv", sep="\t")
            off = len(kx); ex_ = ex_.assign(exp=ex_.exp + off)
            kx = pd.concat([kx, ex_[kx.columns.intersection(ex_.columns)]], ignore_index=True)
            a_exp = np.concatenate([a_exp, ez["exp"] + off]); a_site = np.concatenate([a_site, ez["site"]])
            a_obs = np.concatenate([a_obs, ez["dlogit"]]); a_sig = np.concatenate([a_sig, ez["significant"]]); a_wt = np.concatenate([a_wt, ez["weight"]])
        a_w = a_wt * np.where(a_sig, 1.0, 0.2)
        a_chrom = chrom[a_site]; a_split = split[a_site]
        a_fit = np.nonzero(fit[a_site])[0]; a_fit_sig = a_fit[a_sig[a_fit]]
        a_ev = np.nonzero(ev[a_site])[0]
        exp_cells = [np.array([int(c) for c in str(v).split(",")]) for v in kx.cells]
        exp_cells = [c[train_ct[c]] if train_ct[c].any() else c for c in exp_cells]  # training cell types only, when available
        exp_r = kx.rbp_index.values.astype(int); exp_dz = kx.delta_z.values.astype(np.float32)
        pair_e = np.concatenate([[k] * len(c) for k, c in enumerate(exp_cells)]); pair_c = np.concatenate(exp_cells)
        print(f"anchors: {len(a_fit)} training ({len(a_fit_sig)} significant), {len(a_ev)} on held-out chromosomes", flush=True)

    def g_of(Xc):
        gamma, beta = model.cond(Xc).chunk(2, -1)
        return torch.cat([gamma * model.w.weight[0], (beta * model.w.weight[0]).sum(-1, keepdim=True)], -1)

    def delta_g(r_idx=None):
        """[experiments, 33]: mean over the matched cell types of g(x_c - knockdown) - g(x_c); r_idx overrides the RBP."""
        r_ = exp_r if r_idx is None else np.full(len(exp_r), r_idx)
        Xb = Zt[T(pair_c)]; Xk = Xb.clone()
        Xk[torch.arange(len(pair_c), device=dev), T(r_[pair_e])] += T(exp_dz[pair_e])
        d = g_of(Xk) - g_of(Xb)
        out = torch.zeros(len(exp_r), d.shape[1], device=dev).index_add_(0, T(pair_e), d)
        return out / T(np.bincount(pair_e, minlength=len(exp_r)).astype(np.float32))[:, None]

    exp_fit_sig = [a_fit_sig[a_exp[a_fit_sig] == k] for k in range(len(exp_r))]
    exp_fit_all = [a_fit[a_exp[a_fit] == k] for k in range(len(exp_r))]
    exp_ok = np.array([len(x) >= 20 for x in exp_fit_sig]); exp_p = np.array([len(x) for x in exp_fit_sig], float) * exp_ok
    exp_p = np.sqrt(exp_p); exp_p /= exp_p.sum()

    def anchor_loss_corr(E=16, m=32):
        """1 - Pearson correlation between predicted and measured changes within each sampled experiment."""
        ks = rng.choice(len(exp_r), E, replace=False, p=exp_p)
        b = np.concatenate([np.concatenate([rng.choice(exp_fit_sig[k], m), rng.choice(exp_fit_all[k], m)]) for k in ks])
        h = model.site(T(F[a_site[b]])); H = torch.cat([h, torch.ones_like(h[:, :1])], 1)
        pred = (H * delta_g()[T(a_exp[b])]).sum(1).reshape(E, 2 * m); obs = T(a_obs[b]).reshape(E, 2 * m)
        pc = pred - pred.mean(1, keepdim=True); oc = obs - obs.mean(1, keepdim=True)
        r = (pc * oc).sum(1) / (pc.norm(dim=1) * oc.norm(dim=1)).clamp_min(1e-8)
        return (1 - r).mean()

    def anchor_loss():
        if args.anchor_mode == "corr":
            return anchor_loss_corr()
        b = np.concatenate([rng.choice(a_fit_sig, args.batch // 2), rng.choice(a_fit, args.batch // 2)])
        h = model.site(T(F[a_site[b]])); H = torch.cat([h, torch.ones_like(h[:, :1])], 1)
        pred = (H * delta_g()[T(a_exp[b])]).sum(1)
        w = T(a_w[b].astype(np.float32))
        return ((pred - T(a_obs[b])) ** 2 * w).sum() / w.sum()

    def binom(eta, r, nn_):
        l = r * nn.functional.logsigmoid(eta) + (nn_ - r) * nn.functional.logsigmoid(-eta)
        return -l.sum() / nn_.sum().clamp_min(1)

    def emb_loss():
        idx = rng.choice(fit_idx, args.batch)
        D = model(T(F[idx]), X); r, nn_ = T(Rs_c[idx]), T(Ns_c[idx])
        w = nn_ * cm[None]
        Dc = D - (D * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1e-6)
        return binom(T(offset[idx])[:, None] + Dc, r, nn_)

    def gtex_loss():
        idx = rng.choice(g_fit, args.batch)
        D = model(T(F[idx]), Xg); r, nn_ = T(GRc[idx]), T(GNc[idx])
        Dc = D - (D * nn_).sum(1, keepdim=True) / nn_.sum(1, keepdim=True).clamp_min(1e-6)
        return binom(T(goff[idx])[:, None] + Dc, r, nn_)

    Xall = T(Z)  # all 160 conditions: 145 cell types, then the 15 systems
    def predict(idx):
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 4096):
                out.append(model(T(F[idx[s:s + 4096]]), Xall).cpu().numpy())
        return np.concatenate(out)

    val_idx = np.nonzero(val)[0]; ev_idx = np.nonzero(ev)[0]
    best, bad, state, best_ep = -np.inf, 0, None, 0; t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for _ in range(args.steps_per_epoch):
            loss = emb_loss() + (args.gtex * gtex_loss() if args.gtex > 0 else 0) + (args.anchors * anchor_loss() if args.anchors > 0 else 0)
            opt.zero_grad(); loss.backward(); opt.step()
        Dv = predict(val_idx)
        if args.systems_only:
            vc = score(R[val_idx, n:n + 15], N[val_idx, n:n + 15], Dv[:, n:n + 15], offset[val_idx], trsys, trsys, 50)["corr"]
        else:
            vc = score(Rt[val_idx], Nt[val_idx], Dv[:, :n], offset[val_idx], train_ct, train_ct, 50)["corr"]
        print(f"  epoch {ep + 1}: validation corr (>= 50 reads) {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc is not None and vc > best + 1e-4:
            best, bad, best_ep = vc, 0, ep + 1; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(state)
    De = predict(ev_idx)
    res = dict(trainer="rl_binom", design=args.design, systems=args.systems, systems_only=args.systems_only, gtex=args.gtex, fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best,
               prediction_columns="145 cell types then 15 systems")
    allsys = trsys
    res["condition"] = args.condition; res["holdout_system"] = args.holdout_system
    for MIN in (150, 50):
        res[f"training_cell_types_min{MIN}"] = score(Rt[ev_idx], Nt[ev_idx], De[:, :n], offset[ev_idx], train_ct, train_ct, MIN)
        res[f"held_out_cell_types_min{MIN}"] = score(Rt[ev_idx], Nt[ev_idx], De[:, :n], offset[ev_idx], train_ct, ~train_ct, MIN)
        res[f"systems_min{MIN}"] = score(R[ev_idx, n:n + 15], N[ev_idx, n:n + 15], De[:, n:n + 15], offset[ev_idx], allsys, allsys, MIN)
        if args.holdout_system:
            res[f"held_out_system_min{MIN}"] = score(R[ev_idx, n:n + 15], N[ev_idx, n:n + 15], De[:, n:n + 15], offset[ev_idx], trsys, ~trsys, MIN)
    # knockdown anchors on the held-out chromosomes: per experiment, correlation of predicted and measured change at
    # significant anchors, and the percentile of the true RBP among in-silico knockdowns of all 356 RBPs
    model.eval(); kd = []
    film_kd = args.design == "film" and not custom  # knockdown anchors index the 356-RBP condition
    with torch.no_grad() if film_kd else contextlib.nullcontext():
        H = []
        for s0 in (range(0, len(a_ev), 65536) if film_kd else []):  # the offset design has no site term
            h = model.site(T(F[a_site[a_ev[s0:s0 + 65536]]])); H.append(torch.cat([h, torch.ones_like(h[:, :1])], 1))
        if film_kd:
            H = torch.cat(H); dg_true = delta_g()
            pred_true = (H * dg_true[T(a_exp[a_ev])]).sum(1).cpu().numpy()
            dg_all = torch.stack([delta_g(r_) for r_ in range(Z.shape[1])])  # [rbp, exp, 33]
    from scipy.stats import spearmanr
    for k in (range(len(exp_r)) if film_kd else []):
        m = (a_exp[a_ev] == k) & a_sig[a_ev]
        if m.sum() < 20:
            continue
        idx_k = np.nonzero(m)[0]; obs = a_obs[a_ev][idx_k]
        with torch.no_grad():
            P_all = (H[T(idx_k)][None] * dg_all[:, k][:, None, :]).sum(-1).cpu().numpy()  # [rbp, anchors]
        rs = np.array([spearmanr(obs, P_all[j])[0] if np.std(P_all[j]) > 0 else np.nan for j in range(len(P_all))])
        r_true = spearmanr(obs, pred_true[idx_k])[0]
        kd.append(dict(exp=int(k), rbp=str(kx.rbp[k]), source=str(kx.source[k]), n=int(m.sum()), spearman=float(r_true),
                       percentile=float(np.nanmean(rs <= r_true)), mean_abs_pred=float(np.abs(pred_true[idx_k]).mean()), mean_abs_obs=float(np.abs(obs).mean())))
    if kd:
        sp = np.array([x["spearman"] for x in kd]); pc = np.array([x["percentile"] for x in kd])
        res_kd = dict(experiments=len(kd), mean_spearman=float(np.nanmean(sp)), fraction_positive=float(np.mean(sp > 0)), mean_percentile=float(np.nanmean(pc)),
                      nova2=[x for x in kd if x["rbp"] == "NOVA2"])
    else:
        res_kd = {}
    name = f"rlbinom{'' if args.design == 'film' else '_' + args.design}_fold{args.fold}_seed{args.seed}{args.tag}"
    res["knockdown_held_out"] = res_kd
    (R2 / "runs" / f"{name}.json").write_text(json.dumps(res, indent=1))
    (R2 / "runs" / f"{name}_kd.json").write_text(json.dumps(kd, indent=1))
    np.save(R2 / "runs" / f"{name}_pred.npy", De.astype(np.float16)); np.save(R2 / "runs" / f"{name}_idx.npy", ev_idx)
    torch.save(state, R2 / "runs" / f"{name}.pt")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
