#!/usr/bin/env python3
"""Positive controls, part 3: planted regulators. When the truth is known by construction, does the training recipe of the
round-2 FiLM deviation part plus integrated gradients recover it?

Synthetic labels: the real observed deviations (clipped logit usage minus the per-site offset), plus, at planted target
sites, a term beta_i * (z_r(c) - mean over the site's covered training cell types of z_r), where z_r(c) is the cell-type
z-score of the planted RBP r. Targets are defined by the frozen site features, so a site net can learn them: for each
planted RBP a random direction u in the standardized feature space; score s_i = u . f_i; beta_i = kappa * sigmoid((s_i -
q95) / (0.25 sd(s))), so about 5% of sites carry beta near kappa (target sets of different RBPs are made disjoint).
Training replicates round2_train.py for the main design (film, embed, mse, alt sites, lr 3e-4, wd 1e-2, batch 512 with
half from high-difference genes, early stopping on the validation deviation correlation with patience 5) on fold 0;
the validation correlation is computed against the synthetic labels.
Evaluation at sites no fold-0 model fitted (test, validation and fold-0 chromosomes):
  prediction: Pearson r between the predicted centred deviation and the planted term at target sites
  attribution: integrated gradients from the mean training condition (64 steps), centred on covered training cell
  types, averaged over the 15 training cell types with the highest z of the planted RBP; rank of the planted RBP among
  356 by |attribution|, sign, module rank; target sites against non-target sites; 20-seed-style stability over seeds
Outputs (round2/explain/known/planted/): planted_<tag>.json (models are not kept)
Usage: python explain_known_planted.py --plant NOVA1,SRRM4,ESRP1 --kappa 1.0 --seeds 1,2,3,4,5 --tag strong --gpu 1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import EPS, FOLDS, MIN_EVAL, MIN_MEAN, R2, Deviation, centered, load, logit_u  # noqa: E402
import attrib_lib as al  # noqa: E402
from explain_known import TEST, VAL, rbp_modules  # noqa: E402

OUT = R2 / "explain/known/planted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="NOVA1,SRRM4,ESRP1")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--tag", default="strong")
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; OUT.mkdir(parents=True, exist_ok=True)
    plant = args.plant.split(","); seeds = [int(s) for s in args.seeds.split(",")]
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    C = len(ct); train_ct = ~ct.held_out.values.astype(bool)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = list(e["rbp_names"]); nr = len(names); zct = e["z"][:C].astype(np.float64)
    label_mod, Cz = rbp_modules(zct[train_ct], names)
    chrom, split = sites.chrom.values, sites.split.values
    fit = (split == "train") & ~np.isin(chrom, FOLDS[0]); val = split == "validation"
    unfit = np.isin(chrom, TEST + VAL + FOLDS[0])
    Fs = al.standardized_features(F, sites, 0)
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None, :]
    with np.errstate(all="ignore"):
        offset = np.nanmean(np.where(covm, L, np.nan), 1)
    usable = covm.sum(1) >= 2
    with np.errstate(all="ignore"):
        u = np.where((N >= MIN_EVAL) & train_ct[None, :], R / np.maximum(N, 1), np.nan)
        rng_u = np.nanmax(u, 1) - np.nanmin(u, 1)
    hd_genes = set(sites.gene.values[np.nan_to_num(rng_u) >= 0.2])
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    # planted terms
    prng = np.random.default_rng(12345)
    beta = np.zeros((len(plant), len(sites)), np.float32); taken = np.zeros(len(sites), bool)
    for k, r in enumerate(plant):
        uvec = prng.standard_normal(Fs.shape[1]); uvec /= np.linalg.norm(uvec)
        s = Fs @ uvec; q95 = np.quantile(s[~taken], 0.95); tau = 0.25 * s.std()
        b = args.kappa / (1 + np.exp(-(s - q95) / tau)); b[taken] = 0
        beta[k] = b; taken |= b > args.kappa / 2
    Zc = zct[:, [names.index(r) for r in plant]]  # [C, P]
    with np.errstate(all="ignore"):
        zbar = np.stack([(covm * Zc[:, k][None]).sum(1) / np.maximum(covm.sum(1), 1) for k in range(len(plant))])  # [P, sites]
    planted = np.zeros((len(sites), C), np.float32)
    for k in range(len(plant)):
        planted += beta[k][:, None] * (Zc[:, k][None, :] - zbar[k][:, None])
    obs_dev = np.nan_to_num(L - offset[:, None]) + planted  # synthetic target (only covered pairs are used)
    fit_idx = np.nonzero(fit & usable & alt)[0]; val_idx = np.nonzero(val & usable)[0]
    hd = np.isin(sites.gene.values[fit_idx], list(hd_genes)); pool_hd, pool_all = fit_idx[hd], fit_idx
    print(f"planted {plant} kappa {args.kappa}: targets per RBP {[(int((b > args.kappa / 2).sum()), int((b[fit_idx] > args.kappa / 2).sum())) for b in beta]} (all, fit)", flush=True)
    X_cond = torch.as_tensor(X_cond_np, device=dev); T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    train_mask_ct = T(train_ct)
    Ft = T(Fs)

    def batch_loss(model, idx):
        f = Ft[idx]; nn_ = T(Nc[idx]); cov = (nn_ > 0) & train_mask_ct[None, :] & T(covm[idx])
        d = centered(model(f, X_cond), T(covm[idx]))
        t = T(obs_dev[idx].astype(np.float32)); w = cov.float() * nn_ / (nn_ + 50.0)
        return ((d - t) ** 2 * w).sum() / w.sum().clamp_min(1)

    def val_corr(model, idx):
        with torch.no_grad():
            D = torch.cat([model(Ft[idx[s:s + 4096]], X_cond) for s in range(0, len(idx), 4096)]).cpu().numpy()
        cov = N[idx] >= MIN_EVAL; covt = cov & train_ct[None]; ok = covt.sum(1) >= 2
        tgt = L[idx] + planted[idx]
        with np.errstate(all="ignore"):
            a = tgt - np.nanmean(np.where(covt, tgt, np.nan), 1, keepdims=True)
            b = D - np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
        sel = covt & ok[:, None]
        return float(np.corrcoef(a[sel], b[sel])[0, 1])

    # evaluation sites: never fitted, alternative or not, covered in >= 3 training cell types
    ev = np.nonzero(unfit & ((covm).sum(1) >= 3))[0]
    covt_ev = covm[ev]
    out = dict(plant=plant, kappa=args.kappa, seeds=seeds, n_eval_sites=int(len(ev)), per_rbp={}, runs=[])
    attr = {r: [] for r in plant}; preds = []
    groups = {}
    for k, r in enumerate(plant):
        j = names.index(r); order = np.argsort(-np.where(train_ct, zct[:, j], -np.inf)); g = np.zeros(C, bool); g[order[:15]] = True
        groups[r] = g
    base = X_cond_np[train_ct].mean(0, keepdims=True)
    for seed in seeds:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = Deviation("film", Fs.shape[1], X_cond_np.shape[1], C, n_sys, sys_idx).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        best, best_state, bad, best_ep = -np.inf, None, 0, 0
        steps = max(1, len(fit_idx) // 512); t0 = time.time()
        for ep in range(40):
            model.train()
            for _ in range(steps):
                idx = np.concatenate([rng.choice(pool_hd, 256), rng.choice(pool_all, 256)])
                loss = batch_loss(model, idx); opt.zero_grad(); loss.backward(); opt.step()
            model.eval(); vc = val_corr(model, val_idx)
            print(f"  seed {seed} epoch {ep + 1}: validation correlation (synthetic) {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if vc > best + 1e-4:
                best, bad, best_ep = vc, 0, ep + 1; best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        model.load_state_dict(best_state); model.eval()
        out["runs"].append(dict(seed=seed, best_epoch=best_ep, validation_corr=best))
        H = al.site_h(model, Fs, ev, dev); Gv = al.g_values(model, X_cond_np, dev)
        D = H @ Gv.T
        with np.errstate(all="ignore"):
            Dc = D - np.nanmean(np.where(covt_ev, D, np.nan), 1, keepdims=True)
        preds.append(Dc.astype(np.float32))
        M = torch.as_tensor(al.ig_matrices(model, X_cond_np, base, dev, steps=64), device=dev, dtype=torch.float32)
        Mflat = M.reshape(C, -1); Ht = torch.as_tensor(H, device=dev, dtype=torch.float32); cvt = torch.as_tensor(covt_ev.astype(np.float32), device=dev)
        for r in plant:
            MG = M[torch.as_tensor(groups[r] & train_ct, device=dev)].mean(0)
            A = np.zeros((len(ev), nr), np.float32)
            for s0 in range(0, len(ev), 1500):
                cv = cvt[s0:s0 + 1500]; Mc = (cv @ Mflat / cv.sum(1, keepdim=True)).reshape(len(cv), 33, -1)
                a = torch.einsum("bk,bkd->bd", Ht[s0:s0 + 1500], MG[None] - Mc)
                A[s0:s0 + len(cv)] = (a[:, :nr] + a[:, nr:]).cpu().numpy()
            attr[r].append(A)
        del M
    P = np.mean(preds, 0)
    for k, r in enumerate(plant):
        j = names.index(r); As = np.stack(attr[r]); Ae = As.mean(0)
        tgt = beta[k][ev] > args.kappa / 2; non = (beta.max(0)[ev] < 0.05 * args.kappa)
        g = groups[r]; zG = zct[g & train_ct, j].mean()
        pl = planted[ev]
        # prediction of the planted term at targets
        sel = covt_ev[tgt]
        with np.errstate(all="ignore"):
            pl_c = pl[tgt] - np.nanmean(np.where(sel, pl[tgt], np.nan), 1, keepdims=True)
        r_pred = float(np.corrcoef(pl_c[sel], P[tgt][sel])[0, 1])
        ranks = np.argsort(np.argsort(-np.abs(Ae), 1), 1) + 1
        seed_ranks = np.argsort(np.argsort(-np.abs(As), 2), 2) + 1
        modA = np.stack([Ae[:, label_mod == m].sum(1) for m in range(1, label_mod.max() + 1)], 1)
        mrank = np.argsort(np.argsort(-np.abs(modA), 1), 1) + 1
        m = label_mod[j] - 1
        exp_sign = np.sign(zG)  # beta > 0: the planted RBP raises usage where it is high
        def summ(mask):
            return dict(n=int(mask.sum()), top10_ensemble=float(np.mean(ranks[mask, j] <= 10)),
                        top1_ensemble=float(np.mean(ranks[mask, j] <= 1)),
                        top10_single_seed=float(np.mean(seed_ranks[:, mask, j] <= 10)),
                        median_rank_ensemble=float(np.median(ranks[mask, j])),
                        sign_ok_ensemble=float(np.mean(np.sign(Ae[mask, j]) == exp_sign)),
                        module_top3=float(np.mean(mrank[mask, m] <= 3)),
                        module_sign_ok=float(np.mean(np.sign(modA[mask, m]) == exp_sign)),
                        planted_group_deviation_mean=float(np.nanmean([pl[i][g & covt_ev[i]].mean() - pl[i][covt_ev[i]].mean() if (g & covt_ev[i]).any() else np.nan for i in np.nonzero(mask)[0][:5000]])),
                        predicted_group_deviation_mean=float(np.nanmean([P[i][g & covt_ev[i]].mean() if (g & covt_ev[i]).any() else np.nan for i in np.nonzero(mask)[0][:5000]])))
        pw = []
        for i in np.nonzero(tgt)[0][:200]:
            pw.append(np.mean([np.corrcoef(np.argsort(np.argsort(As[a, i])), np.argsort(np.argsort(As[b, i])))[0, 1]
                               for a in range(len(seeds)) for b in range(a + 1, len(seeds))]))
        cnt = {}
        for i in np.nonzero(tgt)[0]:
            for jj in np.argsort(-np.abs(Ae[i]))[:5]:
                cnt[names[jj]] = cnt.get(names[jj], 0) + 1
        def auc(x, y):  # probability that a target exceeds a non-target
            return float(mannwhitneyu(x, y).statistic / (len(x) * len(y)))
        sA = exp_sign * Ae[:, j]
        out_auc = dict(auc_signed_attribution_targets_vs_non=auc(sA[tgt], sA[non]),
                       auc_abs_attribution_targets_vs_non=auc(np.abs(Ae[tgt, j]), np.abs(Ae[non, j])),
                       auc_neg_rank_targets_vs_non=auc(-ranks[tgt, j], -ranks[non, j]),
                       non_target_95th_percentile_of_signed_attribution=float(np.quantile(sA[non], 0.95)),
                       targets_above_non_target_95th=float(np.mean(sA[tgt] > np.quantile(sA[non], 0.95))))
        out["per_rbp"][r] = dict(group_mean_z=float(zG), **out_auc, module=int(m + 1), module_size=int((label_mod == m + 1).sum()),
                                 module_members=[names[x] for x in np.nonzero(label_mod == m + 1)[0]],
                                 n_rbps_r_ge_0p8=int((Cz[j] >= 0.8).sum() - 1),
                                 prediction_corr_planted_term_at_targets=r_pred,
                                 targets=summ(tgt), non_targets=summ(non),
                                 seed_pairwise_spearman_targets=float(np.mean(pw)) if pw else None,
                                 most_frequent_top5_at_targets=sorted(cnt.items(), key=lambda kv: -kv[1])[:10])
        print(r, json.dumps(out["per_rbp"][r]), flush=True)
    (OUT / f"planted_{args.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
