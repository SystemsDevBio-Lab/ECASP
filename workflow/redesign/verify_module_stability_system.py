#!/usr/bin/env python3
"""Independent check of the system-level signed neuron numbers of explain_modules.py / _report.py, plus two nulls
(verifier scratch script).

Own code path: path-averaged Jacobians of g by 32-node Gauss-Legendre quadrature; the signed system aggregate
S_s(X) = sum_i sum_c a_s[i, c] D(i, c) with a_s[i, c] = cs[i, c] 1[c in s] - (sum_{c' in s} cs[i, c']) w[i, c]
(cs = covered x sign of observed centred deviation, w = covered / n covered), so its attribution is
sum_c B_s[c] Jbar[c] dX[c] with B_s = a_s^T [H, 1]. Split into the site-dependent part (h) and the site-independent
part (the "1" row: beta(x).w, a per-cell-type shift shared by all sites).
Null for the MAP2 canonical-donor effect: the same neuron target (neuron mean - training mean) for the difference of
two random fold-0 sites' h vectors (an arbitrary change of the site vector), selected to have an ensemble neuron
effect of -0.06 to -0.16 like MAP2 (-0.108).
Output: R2/explain/verify/verify_module_stability_system.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, FOLDS, R2, EPS, MIN_EVAL, logit_u  # noqa: E402

dev = "cuda:0"
OUT = R2 / "explain/verify"


def rank_desc(v):
    return (len(v) - rankdata(v, method="ordinal") + 1).astype(int)


def sp(a, b):
    return float(spearmanr(a, b)[0])


def main():
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values; C, dc = X.shape
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = [str(x) for x in e["rbp_names"]]; n = len(names); nova = names.index("NOVA1")
    systems = sorted(set(ct.system.values)); sysv = ct.system.values
    z = e["z"][:C][train].astype(np.float64); zc = z - z.mean(0)
    V = np.linalg.svd(zc, full_matrices=True)[2].T
    Vt = torch.as_tensor(V, device=dev)
    Xt = torch.as_tensor(X, device=dev, dtype=torch.float64)
    base = Xt[torch.as_tensor(train, device=dev)].mean(0, keepdim=True); dX = Xt - base
    dXr = torch.stack([dX[:, :n] @ Vt, dX[:, n:] @ Vt], 1)  # [C, 2, 356]
    xs, ws = np.polynomial.legendre.leggauss(32); xs = (xs + 1) / 2; ws = ws / 2
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    okf = (pooled >= EPS) & (pooled <= 1 - EPS) & (((N >= MIN_EVAL) & train[None]).sum(1) >= 2)
    neuron = sysv == "neuron"; wne = torch.as_tensor(neuron / neuron.sum() - train / train.sum(), device=dev, dtype=torch.float64)

    def jbar(m):
        wv = m.w.weight[0]
        def g_(x):
            ga, be = m.cond(x).chunk(2, -1)
            return torch.cat([ga * wv, (be * wv).sum(-1, keepdim=True)], -1)
        J = torch.zeros(C, 33, dc, device=dev, dtype=torch.float64)
        for a, wt in zip(xs, ws):
            J += float(wt) * torch.func.vmap(torch.func.jacrev(g_))(base + float(a) * dX).detach()
        return J

    def attrib(Bc, J):
        """Bc [C, 33] coefficients -> RBP attribution [356] and rotated [356]."""
        Gc = torch.einsum("ck,ckr->cr", Bc, J)  # [C, 712]
        A = (Gc * dX).sum(0); rbp = A[:n] + A[n:]
        Q = ((Gc[:, :n] @ Vt) * dXr[:, 0] + (Gc[:, n:] @ Vt) * dXr[:, 1]).sum(0)
        return rbp.cpu().numpy(), Q.cpu().numpy()

    def run(fold, seed, trained, need_pairs=False):
        idx = np.load(R2 / f"runs/film_embed_fold{fold}_seed{seed}_v2_idx.npy"); sel = idx[okf[idx]]
        fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[fold])
        mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
        torch.manual_seed(seed)
        m = Deviation("film", 384, dc, C, n_sys, sys_idx)
        if trained:
            m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold{fold}_seed{seed}_v2.pt", map_location="cpu"))
        m = m.double().to(dev).eval()
        with torch.no_grad():
            h = m.site(torch.as_tensor((F[sel] - mu) / sd, device=dev, dtype=torch.float64))
        H = torch.cat([h, torch.ones_like(h[:, :1])], 1)
        covt = (N[sel] >= MIN_EVAL) & train[None]
        L = logit_u(R[sel], N[sel])
        with np.errstate(all="ignore"):
            obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
        cs = np.where(covt, np.sign(np.nan_to_num(obs)), 0.0); w = covt / covt.sum(1, keepdims=True)
        J = jbar(m)
        out = {"n_sites": len(sel)}
        for s in systems:
            ins = (sysv == s)
            a = cs * ins[None] - (cs * ins[None]).sum(1, keepdims=True) * w  # [sites, C]
            at = torch.as_tensor(a, device=dev)
            B = at.T @ H  # [C, 33]
            Bh = B.clone(); Bh[:, 32] = 0; Bb = B - Bh
            npairs = (covt & ins[None]).sum()
            r_all, q_all = attrib(B, J); r_h, q_h = attrib(Bh, J); r_b, q_b = attrib(Bb, J)
            # direct value of the aggregate (completeness)
            with torch.no_grad():
                D = H @ torch.cat([m.cond(Xt).chunk(2, -1)[0] * m.w.weight[0], (m.cond(Xt).chunk(2, -1)[1] * m.w.weight[0]).sum(-1, keepdim=True)], -1).T
            Sval = float((at * D).sum())
            out[s] = dict(rbp=r_all / npairs, rot=q_all / npairs, rbp_h=r_h / npairs, rot_h=q_h / npairs, rbp_b=r_b / npairs, rot_b=q_b / npairs,
                          total=Sval / npairs, comp_err=abs(float(r_all.sum()) - Sval) / npairs)
        if need_pairs:  # neuron target matrices for the MAP2-like null
            Gw = J * wne[:, None, None]
            Wm = (Gw * dX[:, None, :]).sum(0)
            Wr = torch.einsum("ckr,rj,cj->kj", Gw[..., :n], Vt, dXr[:, 0]) + torch.einsum("ckr,rj,cj->kj", Gw[..., n:], Vt, dXr[:, 1])
            out["Hh"] = h.cpu().numpy(); out["Wm"] = Wm.cpu().numpy(); out["Wr"] = Wr.cpu().numpy()
        return out

    T = [run(0, s, True, need_pairs=True) for s in range(1, 21)]
    U = [run(0, s, False) for s in range(1, 21)]
    Fo = [run(f, s, True) for f in (1, 2, 3, 4) for s in (1, 2, 3)]
    res = {"fold0_sites": T[0]["n_sites"], "max_rel_completeness_err": max(T[k][s]["comp_err"] / (abs(T[k][s]["total"]) + 1e-12) for k in range(20) for s in systems)}
    per_sys = {}
    for s in systems:
        Xr = np.array([t[s]["rbp"] for t in T]); Xu = np.array([u[s]["rbp"] for u in U]); Xf = np.array([f[s]["rbp"] for f in Fo])
        Q = np.array([t[s]["rot"] for t in T]); Qf = np.array([f[s]["rot"] for f in Fo])
        tot = np.mean([t[s]["total"] for t in T])
        Xh = np.array([t[s]["rbp_h"] for t in T]); Qh = np.array([t[s]["rot_h"] for t in T]); Qb = np.array([t[s]["rot_b"] for t in T])
        Xb = np.array([t[s]["rbp_b"] for t in T])
        per_sys[s] = {"signed_total": float(tot), "beta_part_share_of_total": float(np.mean([t[s]["rbp_b"].sum() for t in T]) / tot),
                      "rbp_half": sp(Xr[:10].mean(0), Xr[10:].mean(0)), "rbp_pair_mean": float(np.mean([sp(Xr[i], Xr[j]) for i in range(20) for j in range(i + 1, 20)])),
                      "rbp_trained_vs_untrained_same_seed": float(np.mean([sp(Xr[i], Xu[i]) for i in range(20)])),
                      "rbp_xfold_pooled_indep": sp(Xr[3:].mean(0), Xf.mean(0)),
                      "dir10_half": sp(Q[:10, :10].mean(0), Q[10:, :10].mean(0)), "dir10_pair_mean": float(np.mean([sp(Q[i, :10], Q[j, :10]) for i in range(20) for j in range(i + 1, 20)])),
                      "dir10_xfold_pooled_indep": sp(Q[3:, :10].mean(0), Qf[:, :10].mean(0)),
                      "dir10_half_h_only": sp(Qh[:10, :10].mean(0), Qh[10:, :10].mean(0)),
                      "rbp_half_h_only": sp(Xh[:10].mean(0), Xh[10:].mean(0)),
                      "dir_top3_by_abs": [int(k + 1) for k in np.argsort(-np.abs(Q.mean(0)[:40]))[:3]],
                      "dir_top_share": float(Q.mean(0)[np.argmax(np.abs(Q.mean(0)[:40]))] / tot)}
        if s == "neuron":
            per_sys[s].update({
                "nova1_rank_full": int(rank_desc(Xr.mean(0))[nova]), "nova1_rank_halves": [int(rank_desc(Xr[:10].mean(0))[nova]), int(rank_desc(Xr[10:].mean(0))[nova])],
                "nova1_rank_folds1_4_pooled": int(rank_desc(Xf.mean(0))[nova]), "nova1_rank_seeds4_20": int(rank_desc(Xr[3:].mean(0))[nova]),
                "nova1_rank_per_seed": [int(rank_desc(x)[nova]) for x in Xr], "nova1_positive_seeds": int((Xr[:, nova] > 0).sum()),
                "nova1_positive_untrained": int((Xu[:, nova] > 0).sum()), "nova1_positive_fold_models": int((Xf[:, nova] > 0).sum()),
                "nova1_share": float(Xr.mean(0)[nova] / tot),
                "top10": [names[i] for i in np.argsort(-Xr.mean(0))[:10]],
                "dir_values_first5": (Q.mean(0)[:5]).round(5).tolist(), "dir3_share": float(Q.mean(0)[2] / tot),
                "dir_values_first5_h_only": (Qh.mean(0)[:5]).round(5).tolist(), "dir_values_first5_beta_only": (Qb.mean(0)[:5]).round(5).tolist(),
                "nova1_h_only_value": float(Xh.mean(0)[nova]), "nova1_beta_only_value": float(Xb.mean(0)[nova]),
                "nova1_rank_h_only": int(rank_desc(Xh.mean(0))[nova]), "nova1_rank_beta_only": int(rank_desc(Xb.mean(0))[nova]),
                "top10_h_only": [names[i] for i in np.argsort(-Xh.mean(0))[:10]]})
    res["systems"] = per_sys
    keys = ["rbp_half", "rbp_pair_mean", "rbp_trained_vs_untrained_same_seed", "rbp_xfold_pooled_indep", "dir10_half", "dir10_pair_mean", "dir10_xfold_pooled_indep",
            "dir10_half_h_only", "rbp_half_h_only", "beta_part_share_of_total"]
    res["median_over_systems"] = {k: float(np.median([per_sys[s][k] for s in systems])) for k in keys}
    # ---- MAP2-like null: random h differences
    Hh = np.array([t["Hh"] for t in T]); Wm = np.array([t["Wm"] for t in T]); Wr = np.array([t["Wr"] for t in T])  # [20, sites, 32], [20, 33, 712]
    rng = np.random.default_rng(3); ns = Hh.shape[1]
    i1, i2 = rng.integers(0, ns, 40000), rng.integers(0, ns, 40000)
    dH = Hh[:, i1] - Hh[:, i2]  # [20, P, 32]
    A = np.einsum("mpk,mkr->mpr", dH, Wm[:, :32]); A = A[..., :n] + A[..., n:]  # [20, P, 356]
    Qn = np.einsum("mpk,mkj->mpj", dH, Wr[:, :32])
    d = A.sum(-1).mean(0)
    null = {}
    for lab, msk in (("neg_-0.16_to_-0.06", (d <= -0.06) & (d >= -0.16)), ("pos_0.06_to_0.16", (d >= 0.06) & (d <= 0.16))):
        sg = np.sign(d[msk])[:, None]
        E = A[:, msk].mean(0) * sg
        rk = np.array([rank_desc(v)[nova] for v in E])
        h1 = np.array([rank_desc(v)[nova] for v in A[:10, msk].mean(0) * sg]); h2 = np.array([rank_desc(v)[nova] for v in A[10:, msk].mean(0) * sg])
        Qm = Qn[:, msk].mean(0)
        sh3 = Qm[:, 2] / d[msk]
        d5 = [sp(a, b) for a, b in zip(Qn[:10, msk, :5].mean(0), Qn[10:, msk, :5].mean(0))]
        d10 = [sp(a, b) for a, b in zip(Qn[:10, msk, :10].mean(0), Qn[10:, msk, :10].mean(0))]
        rh = [sp(a, b) for a, b in zip(A[:10, msk].mean(0), A[10:, msk].mean(0))]
        seeds_sign = np.array([((A[:, k].sum(-1) * np.sign(d[k])) > 0).sum() for k in np.nonzero(msk)[0]])
        nova_sign = (A[:, msk, nova] * sg[:, 0][None] > 0).sum(0)
        null[lab] = {"pairs": int(msk.sum()), "nova1_rank1_frac": float((rk == 1).mean()), "nova1_top3_frac": float((rk <= 3).mean()),
                     "nova1_rank1_both_halves_frac": float(((h1 == 1) & (h2 == 1)).mean()), "nova1_rank_median": float(np.median(rk)),
                     "nova1_share_median": float(np.median(E[:, nova] / np.abs(d[msk]))),
                     "nova1_sign_toward_effect_seeds_median": float(np.median(nova_sign)),
                     "dir3_share_median": float(np.median(sh3)), "dir3_share_iqr": np.quantile(sh3, [.25, .75]).round(3).tolist(),
                     "dir5_half_spearman_median": float(np.median(d5)), "dir5_half_spearman_ge_0.9_frac": float((np.array(d5) >= 0.9).mean()),
                     "dir10_half_spearman_median": float(np.median(d10)), "rbp_half_spearman_median": float(np.median(rh)),
                     "effect_sign_20_of_20_frac": float((seeds_sign == 20).mean())}
    res["map2_like_null_random_h_differences"] = null
    (OUT / "verify_module_stability_system.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
