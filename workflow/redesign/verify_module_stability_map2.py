#!/usr/bin/env python3
"""Independent check of the MAP2 chr2:209,696,351 G>T numbers of explain_modules_map2.py (verifier scratch script).

Own code path: coordinates checked against the genome; target T(X) = sum_c w_c [D(alt, x_c) - D(ref, x_c)] with
w = neuron mean - training mean; integrated gradients by autograd on the joint path base -> X with 32-node
Gauss-Legendre quadrature (the original uses a 64-step midpoint rule on per-cell-type closed-form Jacobians); own SVD
of RBP z over training cell types; own ranks. Plus a generic null: the same neuron target for every fold-0 held-out
site, to see whether NOVA1 / direction 3 dominate any neuron deviation (not only MAP2).
Output: R2/explain/verify/verify_module_stability_map2.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, FOLDS, R2, EPS, MIN_EVAL  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

dev = "cuda:0"
OUT = R2 / "explain/verify"; OUT.mkdir(parents=True, exist_ok=True)
VPOS, DONOR, CRYPTIC = 209696351, 209696350, 209696349


def rank_desc(v):
    return (len(v) - rankdata(v, method="ordinal") + 1).astype(int)


def main():
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    train = ~ct.held_out.values; neuron = ct.system.values == "neuron"
    C, dc = X.shape; e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = [str(x) for x in e["rbp_names"]]; n = len(names); nova = names.index("NOVA1")
    res = {}
    # ---- coordinates
    g = Genome({"chr2"}); s = g.seq["chr2"]
    res["ref_base_at_variant"] = "ACGTN"[s[VPOS - 1]]
    res["ref_context_209696341_209696360"] = "".join("ACGTN"[c] for c in s[VPOS - 11:VPOS + 9])
    rows = sites[(sites.chrom == "chr2") & sites.pos.between(DONOR - 5, DONOR + 5)]
    res["sites_rows_near"] = rows[["gene", "strand", "type", "pos", "split"]].astype(str).values.tolist()
    # ---- features (fold-0 standardization)
    chrom, split = sites.chrom.values, sites.split.values
    fit = (split == "train") & ~np.isin(chrom, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    W = [g.windows(["chr2"], [p], ["+"])[0].copy() for p in (CRYPTIC, CRYPTIC, DONOR, DONOR)]
    assert W[1][VPOS - CRYPTIC + WIN] == 2 and W[3][VPOS - DONOR + WIN] == 2  # G
    W[1][VPOS - CRYPTIC + WIN] = 3; W[3][VPOS - DONOR + WIN] = 3  # T
    res["donor_dinucleotide_ref_alt_canonical"] = ["".join("ACGTN"[c] for c in W[2][WIN + 1:WIN + 3]), "".join("ACGTN"[c] for c in W[3][WIN + 1:WIN + 3])]
    res["donor_dinucleotide_ref_alt_cryptic"] = ["".join("ACGTN"[c] for c in W[0][WIN + 1:WIN + 3]), "".join("ACGTN"[c] for c in W[1][WIN + 1:WIN + 3])]
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack(W), device=dev)).float()
    # precision of recomputed vs stored features on 8 random chr2 sites
    rng = np.random.default_rng(5); chk = rng.choice(np.nonzero(chrom == "chr2")[0], 8, replace=False)
    with torch.no_grad():
        fr = trunk(torch.as_tensor(g.windows(chrom[chk], sites.pos.values[chk], sites.strand.values[chk]), device=dev)).cpu().numpy()
    res["stored_vs_recomputed_features_8_random_chr2_sites_max_abs_std_units"] = float(np.abs(fr - (F[chk] - mu) / sd).max())
    # ---- PCA (own)
    z = e["z"][:C][train].astype(np.float64); zc = z - z.mean(0)
    _, sv, Vt = np.linalg.svd(zc, full_matrices=True); V = Vt.T
    res["var_frac_first5"] = (sv[:5] ** 2 / (sv ** 2).sum()).round(4).tolist()
    # identify the neural direction among the first 5 by loadings of ELAVL4/SRRM4/NOVA1
    neural = [names.index(x) for x in ("ELAVL3", "ELAVL4", "SRRM4", "CELF3", "NOVA1")]
    res["neural_gene_loadings_first5_dirs"] = V[neural, :5].round(3).tolist()
    Vt_t = torch.as_tensor(V, device=dev)
    # neuron input displacement on directions
    Zn = e["z"][:C][neuron & train].astype(np.float64)
    proj = (Zn @ V).mean(0)
    res["neuron_mean_score_first5"] = proj[:5].round(2).tolist()
    res["neuron_share_of_squared_input_on_dir3"] = float(((Zn @ V)[:, 2] ** 2).sum() / (Zn ** 2).sum())
    Xt = torch.as_tensor(X, device=dev, dtype=torch.float64)
    base = Xt[torch.as_tensor(train, device=dev)].mean(0, keepdim=True)
    dX = Xt - base
    w = torch.as_tensor(neuron / neuron.sum() - train / train.sum(), device=dev, dtype=torch.float64)
    xs, ws = np.polynomial.legendre.leggauss(32); xs = (xs + 1) / 2; ws = ws / 2

    def gfun(model):
        wv = model.w.weight[0].double()
        def g_(x):
            ga, be = model.cond(x).chunk(2, -1)
            return torch.cat([ga * wv, (be * wv).sum(-1, keepdim=True)], -1)
        return g_

    def Wmats(model):
        """[33, 712] RBP-input matrix and [33, 356] rotated matrix of the neuron target for site vector [h, 1]."""
        model = model.double()
        g_ = gfun(model)
        Jb = torch.zeros(C, 33, dc, device=dev, dtype=torch.float64)
        for a, wt in zip(xs, ws):
            Jb += float(wt) * torch.func.vmap(torch.func.jacrev(g_))(base + float(a) * dX).detach()
        Gw = Jb * w[:, None, None]  # gradient of sum_c w_c g(x_c) wrt x_c
        Wm = (Gw * dX[:, None, :]).sum(0)  # [33, 712]
        Wr = torch.einsum("ckr,rj,cj->kj", Gw[..., :n], Vt_t, dX[:, :n] @ Vt_t) + torch.einsum("ckr,rj,cj->kj", Gw[..., n:], Vt_t, dX[:, n:] @ Vt_t)
        return Wm, Wr

    def hvec(model, f):
        with torch.no_grad():
            h = model.site(f.double())
        return torch.cat([h, torch.ones_like(h[:, :1])], 1)

    def target_direct(model, X_):
        """T for the canonical donor via a plain forward pass (for completeness)."""
        with torch.no_grad():
            D = model(feats.double(), X_)  # [4, C]
        return (D * w[None]).sum(1)

    def build(fold, seed, trained):
        torch.manual_seed(seed)
        m = Deviation("film", 384, dc, C, n_sys, sys_idx)
        if trained:
            m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold{fold}_seed{seed}_v2.pt", map_location="cpu"))
        return m.to(dev).eval()

    # ---- fold-0 held-out sites for the generic null (same filter as the analysis)
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    idx0 = np.load(R2 / "runs/film_embed_fold0_seed1_v2_idx.npy")
    ok = (pooled >= EPS) & (pooled <= 1 - EPS) & (((N >= MIN_EVAL) & train[None]).sum(1) >= 2)
    sel = idx0[ok[idx0]]
    Fs = torch.as_tensor((F[sel] - mu) / sd, device=dev, dtype=torch.float64)
    res["fold0_sites_after_filter"] = int(len(sel))

    out = {}
    for kind, fold, seeds in (("trained", 0, range(1, 21)), ("untrained", 0, range(1, 21)), ("folds1_4", None, None)):
        lst = []
        combos = [(0, s) for s in seeds] if fold is not None else [(f, s) for f in (1, 2, 3, 4) for s in (1, 2, 3)]
        for f, s in combos:
            m = build(f, s, kind != "untrained")
            Wm, Wr = Wmats(m)
            H = hvec(m, feats)
            T = target_direct(m, Xt)
            Tb = target_direct(m, base)
            A = (H @ Wm).cpu().numpy(); Q = (H @ Wr).cpu().numpy()
            rec = {"T": T.cpu().numpy(), "Tbase": Tb.cpu().numpy(), "A": A, "Q": Q}
            if kind == "trained" and f == 0:
                Hs = torch.cat([hvec(m, Fs[i:i + 4096]) for i in range(0, len(sel), 4096)])
                rec["site_rbp"] = ((Hs @ Wm)[:, :n] + (Hs @ Wm)[:, n:]).float().cpu().numpy()
                rec["site_rot"] = (Hs @ Wr).float().cpu().numpy()
            lst.append(rec)
        out[kind] = lst
    # ---- MAP2 targets
    tg = {"cryptic_alt": lambda v: v[1], "cryptic_effect": lambda v: v[1] - v[0], "canonical_effect": lambda v: v[3] - v[2]}
    res["targets"] = {}
    for t, fn in tg.items():
        r = {}
        dv = {k: np.array([fn(x["T"]) for x in out[k]]) for k in out}
        comp = max(float(abs(fn(x["A"].sum(1)) - (fn(x["T"]) - fn(x["Tbase"])))) for x in out["trained"])
        compr = max(float(abs(fn(x["Q"].sum(1)) - fn(x["A"].sum(1)))) for x in out["trained"])
        r["completeness_max_abs_err_rbp"] = comp; r["rotated_vs_rbp_sum_max_abs_diff"] = compr
        r["T_base_max_abs"] = max(float(abs(fn(x["Tbase"]))) for x in out["trained"])
        r["neuron_effect_trained_mean"] = float(dv["trained"].mean()); r["trained_positive"] = int((dv["trained"] > 0).sum())
        r["neuron_effect_folds1_4_mean"] = float(dv["folds1_4"].mean()); r["folds1_4_positive"] = int((dv["folds1_4"] > 0).sum())
        r["neuron_effect_untrained_mean"] = float(dv["untrained"].mean())
        rb = {k: np.array([fn(x["A"])[:n] + fn(x["A"])[n:] for x in out[k]]) for k in out}
        rq = {k: np.array([fn(x["Q"]) for x in out[k]]) for k in out}
        sg = np.sign(dv["trained"].mean())
        Xr = rb["trained"] * sg; Xf = rb["folds1_4"] * sg; Xu = rb["untrained"] * sg
        r["rbp_half_spearman"] = float(spearmanr(Xr[:10].mean(0), Xr[10:].mean(0))[0])
        r["rbp_xfold_seeds4_20_vs_folds1_4"] = float(spearmanr(Xr[3:].mean(0), Xf.mean(0))[0])
        r["nova1_rank_toward_effect"] = {"full": int(rank_desc(Xr.mean(0))[nova]), "half1": int(rank_desc(Xr[:10].mean(0))[nova]),
                                         "half2": int(rank_desc(Xr[10:].mean(0))[nova]), "folds1_4": int(rank_desc(Xf.mean(0))[nova]),
                                         "untrained_avg": int(rank_desc(Xu.mean(0))[nova]),
                                         "per_seed": [int(rank_desc(x)[nova]) for x in Xr], "per_fold_model": [int(rank_desc(x)[nova]) for x in Xf]}
        r["nova1_share"] = float(Xr.mean(0)[nova] / abs(dv["trained"].mean()))
        r["nova1_sign_toward_effect"] = {"trained": int((Xr[:, nova] > 0).sum()), "folds1_4": int((Xf[:, nova] > 0).sum()), "untrained": int((Xu[:, nova] > 0).sum())}
        r["top10_toward_effect"] = [names[i] for i in np.argsort(-Xr.mean(0))[:10]]
        for k in (5, 10):
            Qt = rq["trained"][:, :k]; Qf = rq["folds1_4"][:, :k]
            r[f"dir{k}_half_spearman"] = float(spearmanr(Qt[:10].mean(0), Qt[10:].mean(0))[0])
            r[f"dir{k}_xfold"] = float(spearmanr(Qt[3:].mean(0), Qf.mean(0))[0])
        qm = rq["trained"].mean(0)
        r["dir_values_first5"] = qm[:5].round(4).tolist()
        r["dir3_share"] = float(qm[2] / dv["trained"].mean())
        r["dir_signs_same_as_mean_first5_trained"] = [int((np.sign(rq["trained"][:, k]) == np.sign(qm[k])).sum()) for k in range(5)]
        r["dir_signs_same_as_mean_first5_folds"] = [int((np.sign(rq["folds1_4"][:, k]) == np.sign(qm[k])).sum()) for k in range(5)]
        res["targets"][t] = r
    # ---- generic null: same neuron target for every fold-0 held-out site
    SR = np.array([x["site_rbp"] for x in out["trained"]])  # [20, sites, 356]
    SQ = np.array([x["site_rot"] for x in out["trained"]])
    d = SR.sum(-1).mean(0)  # ensemble neuron centred deviation per site (natural reference sequence)
    E = SR.mean(0); Eq = SQ.mean(0)
    null = {"sites": int(len(d)), "abs_dev_quantiles_50_90_99": np.quantile(np.abs(d), [.5, .9, .99]).round(4).tolist(),
            "frac_sites_neg": float((d < 0).mean())}
    for lab, msk in (("neg_dev_le_-0.05", d <= -0.05), ("pos_dev_ge_0.05", d >= 0.05), ("abs_dev_ge_0.05", np.abs(d) >= 0.05), ("all", np.ones(len(d), bool))):
        sgn = np.sign(d[msk])[:, None]
        rk = np.array([rank_desc(v)[nova] for v in E[msk] * sgn])
        h1 = np.array([rank_desc(v)[nova] for v in SR[:10, msk].mean(0) * sgn]); h2 = np.array([rank_desc(v)[nova] for v in SR[10:, msk].mean(0) * sgn])
        sh3 = Eq[msk, 2] / d[msk]
        hs = [spearmanr(a, b)[0] for a, b in zip(SQ[:10, msk, :5].mean(0), SQ[10:, msk, :5].mean(0))]
        hsr = [spearmanr(a, b)[0] for a, b in zip(SR[:10, msk].mean(0), SR[10:, msk].mean(0))]
        top1 = np.array([names[int(np.argmax(v))] for v in E[msk] * sgn])
        u, c = np.unique(top1, return_counts=True); o = np.argsort(-c)[:5]
        null[lab] = {"n": int(msk.sum()), "nova1_rank_toward_effect_median": float(np.median(rk)), "nova1_rank1_frac": float((rk == 1).mean()),
                     "nova1_top3_frac": float((rk <= 3).mean()), "nova1_rank1_both_halves_frac": float(((h1 == 1) & (h2 == 1)).mean()),
                     "nova1_top3_both_halves_frac": float(((h1 <= 3) & (h2 <= 3)).mean()),
                     "dir3_share_median": float(np.median(sh3)), "dir3_share_iqr": np.quantile(sh3, [.25, .75]).round(3).tolist(),
                     "dir5_half_spearman_median": float(np.nanmedian(hs)), "rbp_half_spearman_median": float(np.nanmedian(hsr)),
                     "most_common_top1_rbp": [(str(u[i]), int(c[i])) for i in o]}
    res["generic_null_fold0_sites_neuron_target"] = null
    (OUT / "verify_module_stability_map2.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
