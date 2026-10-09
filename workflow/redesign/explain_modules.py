#!/usr/bin/env python3
"""Reproducibility of gradient attributions across independently trained models, at three levels: single RBPs,
co-expression modules of RBPs, and principal directions of RBP expression. Compute stage.

Models: FiLM deviation parts of CV fold 0 (run tag v2, seeds 1-20) and of folds 1-4 (v2, seeds 1-3).
Sites: each fold's held-out sites (the _idx.npy of the run) that are alternative (pooled usage over training cell types
within [0.02, 0.98]) and have >= 150 spanning reads in >= 2 training cell types.
Attribution: integrated gradients over the condition vector, 64 midpoint steps from the mean training condition,
centred over the covered training cell types of each site, in closed form (site vector [h_i, 1] times a per-cell-type
matrix; see attrib_lib.py). The centred attributions of a (site, cell type) pair sum to its centred predicted deviation.
Units on which attributions are expressed (all exact linear re-expressions, each set sums to the same total):
  rbp       356 RBPs (system entry + cell-type-minus-system entry)
  modK      co-expression modules: Ward clustering of the RBP z profiles over the 117 training cell types after
            centring and scaling each profile to unit norm (Euclidean distance^2 = 2 (1 - correlation)), cut at
            K = 5, 10, 20, 40, 80 clusters; module attribution = sum of its members' attributions
  pcrot     integrated gradients in the rotated basis of principal directions v_k of RBP z over training cell types:
            sum over the two blocks of (v_k . input difference) x (v_k . path-averaged gradient); first 40 directions,
            then one unit for the remaining 316 (their sum)
  pcproj    RBP attribution vector projected on the first 20 principal loadings (not additive; secondary)
Aggregates per model and system, over (site, training cell type of the system) pairs with >= 150 spanning reads:
  signed   mean of attribution x sign(observed centred logit deviation)
  absolute mean of |attribution|
  (saved as sums per training cell type with pair counts, so any grouping of cell types can be formed later)
Per-site arrays (fold 0): for 1,000 random sites and every MAP2 site passing the filter, the attribution averaged over
each system's training cell types (all of them, the model predicts everywhere).
Initialization check (--init): every training run starts from torch.manual_seed(seed), so the untrained model of each
seed can be rebuilt exactly; same pipeline on the rebuilt models of folds 0-4 -> agg_fold{0..4}_init.npz, persite_fold0_init.npz,
checks_init.json (with the correlation of rebuilt and trained weights, which must be far above that between seeds).
Outputs in R2/explain/modules/: units.npz, agg_fold{0..4}.npz (per-cell-type sums), persite_fold0.npz, checks.json
Usage: python explain_modules.py --gpu 1 [--init]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, R2, MIN_EVAL, EPS, Deviation  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, g_fn, g_values, ig_matrices  # noqa: E402

OUT = R2 / "explain/modules"
CUTS = [5, 10, 20, 40, 80]
NPC, NPROJ, STEPS = 40, 20, 64
MAP2 = "ENSG00000078018"


def path_jacobian(model, X_cond, base, dev, steps=STEPS):
    """[C, 33, d_cond]: path-averaged dg/dx on the straight path base -> x_c (same midpoint rule as attrib_lib)."""
    g = g_fn(model); X = torch.as_tensor(X_cond, device=dev); b = torch.as_tensor(base, device=dev).reshape(1, -1)
    Jbar = torch.zeros(X.shape[0], 33, X.shape[1], device=dev, dtype=torch.float64)
    for a in (np.arange(steps) + 0.5) / steps:
        Jbar += torch.func.vmap(torch.func.jacrev(g))(b + float(a) * (X - b)).detach().double() / steps
    return Jbar


def unit_matrices(Jbar, dX, V, mods, n):
    """[C, 33, n_units]: per-cell-type matrices whose product with a site vector gives the attributions on all units."""
    M = Jbar * dX[:, None, :]
    Ur = M[..., :n] + M[..., n:]
    out = [Ur] + [Ur @ Mk for Mk in mods]
    Q = (Jbar[..., :n] @ V) * (dX[:, :n] @ V)[:, None, :] + (Jbar[..., n:] @ V) * (dX[:, n:] @ V)[:, None, :]
    out += [Q[..., :NPC], Q[..., NPC:].sum(-1, keepdim=True), Ur @ V[:, :NPROJ]]
    return torch.cat(out, -1)


def build_units(e):
    names = [str(x) for x in e["rbp_names"]]; n = len(names)
    z = e["z"][e["train"]].astype(np.float64)  # 117 training cell types x 356
    zc = z - z.mean(0)
    prof = zc / np.linalg.norm(zc, axis=0)
    Lk = linkage(prof.T, "ward")
    labels = {K: fcluster(Lk, K, "maxclust") - 1 for K in CUTS}
    _, s, Vt = np.linalg.svd(zc, full_matrices=True)
    V = Vt.T  # [356, 356]; columns beyond rank 116 complete the basis
    # orient each direction so that its loading on the 356 RBPs sums to a positive number (projection units only)
    V = V * np.sign(V.sum(0) + 1e-12)[None]
    var = np.zeros(n); var[:len(s)] = s ** 2; frac = var / var.sum()
    unit_names = list(names)
    groups = {"rbp": (0, n)}
    pos = n
    for K in CUTS:
        unit_names += [f"mod{K}_{k}" for k in range(K)]; groups[f"mod{K}"] = (pos, pos + K); pos += K
    unit_names += [f"pc{k + 1}" for k in range(NPC)] + ["pc_rest"]; groups["pcrot"] = (pos, pos + NPC + 1); pos += NPC + 1
    unit_names += [f"proj_pc{k + 1}" for k in range(NPROJ)]; groups["pcproj"] = (pos, pos + NPROJ); pos += NPROJ
    return names, labels, V, frac, unit_names, groups


def run_fold(fold, seeds, tag, sites, ct, R, N, F, X_cond, sys_idx, n_sys, mats, dev, persite=None, init=False):
    names, labels, V, frac, unit_names, groups = mats
    n = len(names); C = len(ct)
    train_ct = ~ct.held_out.values
    systems = sorted(set(ct.system.values))
    idx_all = np.load(R2 / f"runs/film_embed_fold{fold}_seed{seeds[0]}_{tag}_idx.npy")
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    covt_all = (N >= MIN_EVAL) & train_ct[None]
    sel = idx_all[alt[idx_all] & (covt_all[idx_all].sum(1) >= 2)]
    covt = covt_all[sel]
    L = logit_u(R[sel], N[sel])
    with np.errstate(all="ignore"):
        obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
    sgn = np.where(covt, np.sign(np.nan_to_num(obs)), 0.0)
    Fs = standardized_features(F, sites, fold)
    base = X_cond[train_ct].mean(0)
    dX = torch.as_tensor(X_cond - base[None], device=dev, dtype=torch.float64)
    Vt_ = torch.as_tensor(V, device=dev); mods_t = []
    for K in CUTS:
        Mk = np.zeros((n, K)); Mk[np.arange(n), labels[K]] = 1; mods_t.append(torch.as_tensor(Mk, device=dev))
    S = np.zeros((C, n_sys)); S[np.arange(C), sys_idx] = 1; S = S * train_ct[:, None]  # training cell types per system
    St = torch.as_tensor(S, device=dev); Smean = St / St.sum(0, keepdim=True)
    covt_t = torch.as_tensor(covt, device=dev, dtype=torch.float64)
    w_t = covt_t / covt_t.sum(1, keepdim=True)
    sgn_t = torch.as_tensor(sgn, device=dev)
    nu = len(unit_names)
    signed = np.zeros((len(seeds), C, nu)); absol = np.zeros((len(seeds), C, nu))
    dsig = np.zeros((len(seeds), C)); dabs = np.zeros((len(seeds), C))
    if persite is not None:
        prow = np.nonzero(np.isin(sel, persite))[0]
        pmap = {r: k for k, r in enumerate(prow)}
        Ps = np.zeros((len(seeds), len(prow), n_sys, nu), np.float32)
    checks = []
    for m, seed in enumerate(seeds):
        t0 = time.time()
        path = R2 / f"runs/film_embed_fold{fold}_seed{seed}_{tag}.pt"
        model = load_film(path, F.shape[1], X_cond.shape[1], C, n_sys, sys_idx, dev)
        if init:  # rebuild the untrained model exactly as round2_train.main did before training
            torch.manual_seed(seed)
            m0 = Deviation("film", F.shape[1], X_cond.shape[1], C, n_sys, sys_idx).to(dev).eval()
            wcorr = {k: float(np.corrcoef(model.state_dict()[k].flatten().cpu().numpy(), v.flatten().cpu().numpy())[0, 1])
                  for k, v in m0.state_dict().items() if k in ("cond.1.weight", "cond.3.weight", "site.net.0.weight")}
            model = m0
        H = torch.as_tensor(site_h(model, Fs, sel, dev), device=dev)
        Jbar = path_jacobian(model, X_cond, base, dev)
        if m == 0:  # Jbar x input difference must equal attrib_lib's integrated-gradient matrices
            Mref = ig_matrices(model, X_cond, base, dev, steps=STEPS)
            chk_ig = float(np.abs((Jbar * dX[:, None, :]).cpu().numpy() - Mref).max())
        U = unit_matrices(Jbar, dX, Vt_, mods_t, n)
        G = torch.as_tensor(g_values(model, X_cond, dev), device=dev)
        err = {"rbp": 0.0, "mod5": 0.0, "mod80": 0.0, "pcrot": 0.0}; dmean = []
        for s0 in range(0, len(sel), 512):
            sl = slice(s0, s0 + 512)
            Hc, wc = H[sl], w_t[sl]
            P = torch.einsum("ik,cku->icu", Hc, U)
            A = P - torch.einsum("ic,icu->iu", wc, P)[:, None]
            D = Hc @ G.T; Dc = D - (wc * D).sum(1, keepdim=True)
            for k in err:
                a, b = groups[k]
                err[k] = max(err[k], float((A[..., a:b].sum(-1) - Dc).abs().max()))
            dmean.append(float(Dc.abs().mean()))
            cs = covt_t[sl] * sgn_t[sl]
            signed[m] += torch.einsum("ic,icu->cu", cs, A).cpu().numpy()
            absol[m] += torch.einsum("ic,icu->cu", covt_t[sl], A.abs()).cpu().numpy()
            dsig[m] += torch.einsum("ic,ic->c", cs, Dc).cpu().numpy()
            dabs[m] += torch.einsum("ic,ic->c", covt_t[sl], Dc.abs()).cpu().numpy()
            if persite is not None:
                rows = [r for r in range(s0, min(s0 + 512, len(sel))) if r in pmap]
                if rows:
                    loc = torch.as_tensor([r - s0 for r in rows], device=dev)
                    Ps[m, [pmap[r] for r in rows]] = torch.einsum("icu,cs->isu", A[loc], Smean).float().cpu().numpy()
        checks.append({"seed": seed, "max_abs_error_sum_vs_centred_deviation": err, "mean_abs_centred_deviation": float(np.mean(dmean)),
                       **({"weight_corr_rebuilt_init_vs_trained": wcorr} if init else {}),
                       **({"jbar_times_dx_vs_attrib_lib_ig_max_abs_diff": chk_ig} if m == 0 else {})})
        print(f"fold {fold} seed {seed}: {len(sel)} sites, completeness errors {err}, {time.time() - t0:.1f}s", flush=True)
    out = dict(signed_sum=signed, absolute_sum=absol, n_cov_ct=covt.sum(0), seeds=np.array(seeds),
               d_signed_sum=dsig, d_abs_sum=dabs, sites=sel, systems=np.array(systems))
    sfx = "_init" if init else ""
    np.savez_compressed(OUT / f"agg_fold{fold}{sfx}.npz", **out)
    if persite is not None:
        np.savez_compressed(OUT / f"persite_fold0{sfx}.npz", A=Ps.astype(np.float16), sites=sel[prow], genes=sites.gene.values[sel[prow]],
                            pos=sites.pos.values[sel[prow]], type=sites.type.values[sel[prow]], seeds=np.array(seeds), systems=np.array(systems),
                            n_cov_ct=covt[prow].astype(np.int8))
    return checks, sel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--init", action="store_true"); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    OUT.mkdir(parents=True, exist_ok=True)
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    mats = build_units(e)
    names, labels, V, frac, unit_names, groups = mats
    np.savez_compressed(OUT / "units.npz", rbp_names=np.array(names), unit_names=np.array(unit_names),
                        groups=json.dumps(groups), V=V, var_frac=frac, **{f"labels{K}": labels[K] for K in CUTS})
    # per-site sample: 1,000 random fold-0 sites plus every MAP2 site passing the filter
    train_ct = ~ct.held_out.values
    idx0 = np.load(R2 / "runs/film_embed_fold0_seed1_v2_idx.npy")
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    ok = (pooled >= EPS) & (pooled <= 1 - EPS) & (((N >= MIN_EVAL) & train_ct[None]).sum(1) >= 2)
    sel0 = idx0[ok[idx0]]
    rnd = np.sort(np.random.default_rng(0).choice(sel0, 1000, replace=False))
    map2 = sel0[sites.gene.values[sel0] == MAP2]
    persite = np.union1d(rnd, map2)
    checks = {}
    if args.init:
        checks["fold0_init"], _ = run_fold(0, list(range(1, 21)), "v2", sites, ct, R, N, F, X_cond, sys_idx, n_sys, mats, dev, persite=persite, init=True)
        for f in (1, 2, 3, 4):
            checks[f"fold{f}_init"], _ = run_fold(f, [1, 2, 3], "v2", sites, ct, R, N, F, X_cond, sys_idx, n_sys, mats, dev, init=True)
        (OUT / "checks_init.json").write_text(json.dumps(checks, indent=1))
        return
    checks["fold0"], _ = run_fold(0, list(range(1, 21)), "v2", sites, ct, R, N, F, X_cond, sys_idx, n_sys, mats, dev, persite=persite)
    for f in (1, 2, 3, 4):
        checks[f"fold{f}"], _ = run_fold(f, [1, 2, 3], "v2", sites, ct, R, N, F, X_cond, sys_idx, n_sys, mats, dev)
    checks["persite"] = {"random_sites": int(len(rnd)), "map2_sites": int(len(map2)), "map2_in_random": int(np.isin(map2, rnd).sum())}
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
