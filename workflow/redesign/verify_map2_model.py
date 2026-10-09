#!/usr/bin/env python3
"""Independent verification of explain_map2_model*.py (MAP2 chr2:209,696,351 G>T attributions).

Independent code paths: windows sliced directly from the genome array; deviations from Deviation.forward (not g_fn);
integrated gradients by autograd through the full forward (64 midpoint steps), centring constants fixed at the actual
conditions; average parts retrained with a different seed; own random null sample (different RNG) with a closed form
written here from model.cond's Jacobian (checked against per-site autograd on a few sites).
Output: R2/explain/verify/verify_map2_model.json
Usage: python verify_map2_model.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN, EPS  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

VPOS, CAN, CRY = 209696351, 209696350, 209696349
OUT = R2 / "explain/verify"
MODELS = ([(0, s, f"film_embed_fold0_seed{s}_v2.pt") for s in range(1, 21)]
          + [(f, s, f"film_embed_fold{f}_seed{s}_v2.pt") for f in (1, 2, 3, 4) for s in (1, 2, 3)]
          + [(-1, s, f"film_embed_fold-1_seed{s}_final2.pt") for s in (1, 2, 3)])
STEPS = 64


def rank_desc(v, j):
    return int((v > v[j]).sum()) + 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--nnull", type=int, default=1000)
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    OUT.mkdir(parents=True, exist_ok=True)
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values; isneu = ct.system.values == "neuron"
    neu_all = np.nonzero(isneu)[0]; neu_tr = np.nonzero(isneu & train)[0]
    oth = np.nonzero(train & ~isneu)[0]; trn = np.nonzero(train)[0]
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    rbp = [str(x) for x in e["rbp_names"]]; conds = [str(x) for x in e["conditions"]]; NR = len(rbp)
    iN1, iN2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    res = {"n_neuron_all": int(len(neu_all)), "n_neuron_training": int(len(neu_tr)), "n_other_training": int(len(oth))}

    # ---- input-side checks: NOVA1 neuron z, base ----
    zsn = e["z"][conds.index("system:neuron")].astype(np.float64)
    base = X_cond[train].mean(0).astype(np.float64)
    xin = np.concatenate([zsn, np.zeros(NR)]) - base
    res["neuron_system_z"] = {"NOVA1": float(zsn[iN1]), "max_rbp": rbp[int(np.argmax(zsn))], "max": float(zsn.max()),
                              "NOVA1_rank_abs_z": rank_desc(np.abs(zsn), iN1),
                              "NOVA1_rank_abs_system_input_minus_base": rank_desc(np.abs(xin[:NR]), iN1),
                              "top5_abs_z": [(rbp[j], float(zsn[j])) for j in np.argsort(-np.abs(zsn))[:5]]}

    # ---- sequence and site checks ----
    rows = np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == CAN) & (sites.type.values == "donor"))[0]
    can_row = int(rows[0])
    g = Genome({"chr2"}); s = g.seq["chr2"]
    res["sequence_209696345_356"] = "".join("ACGTN"[s[p - 1]] for p in range(209696345, 209696357))
    res["canonical_row"] = can_row; res["strand"] = sites.strand.values[can_row]
    def win(p, alt):
        w = s[p - 1 - WIN:p + WIN].copy(); assert len(w) == 2 * WIN + 1
        k = VPOS - 1 - (p - 1 - WIN); assert s[VPOS - 1] == 2  # G
        if alt:
            w[k] = 3
        return w
    W = np.stack([win(CAN, False), win(CAN, True), win(CRY, False), win(CRY, True)])
    trunk = TrunkFeatures(0, np.zeros(384, np.float32), np.ones(384, np.float32)).to(dev).eval()
    with torch.no_grad():
        raw = trunk(torch.as_tensor(W, device=dev)).float().cpu().numpy().astype(np.float64)
    res["feature_corr_can_ref_vs_stored"] = float(np.corrcoef(raw[0], F[can_row])[0, 1])
    # observed counts at the canonical donor
    Rr, Nn = R[can_row].astype(float), N[can_row].astype(float)
    a, b_, c, d_ = Rr[neu_all].sum(), Nn[neu_all].sum(), Rr[oth].sum(), Nn[oth].sum()
    a8, b8 = Rr[neu_tr].sum(), Nn[neu_tr].sum()
    res["observed_canonical"] = {"neuron_all10": [a, b_, a / b_], "neuron_training8": [a8, b8, a8 / b8], "other_training": [c, d_, c / d_],
                                 "fisher_p_all10": float(fisher_exact([[a, b_ - a], [c, d_ - c]])[1]),
                                 "logit_diff_all10": float(np.log(a / (b_ - a)) - np.log(c / (d_ - c))),
                                 "observed_mean_logit_covered": float(logit_u(Rr, Nn)[(Nn >= MIN_MEAN) & train].mean())}

    # ---- per model: values, autograd IG, manuscript gradient x input ----
    systems = sorted(set(ct.system.values))
    Xs = np.stack([np.concatenate([e["z"][conds.index(f"system:{q}")], np.zeros(NR, np.float32)]) for q in systems])
    X_all = torch.as_tensor(np.concatenate([X_cond, Xs]), device=dev, dtype=torch.float32)
    sn = 145 + systems.index("neuron")
    bt = torch.as_tensor(base, device=dev, dtype=torch.float32)[None]
    X145 = X_all[:145]
    trm = torch.as_tensor(trn, device=dev)
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    with np.errstate(all="ignore"):
        offset = np.nanmean(np.where(covm, L, np.nan), 1)
    pm = np.load(R2 / "explain/map2_model/per_model.npz", allow_pickle=True)
    their_A = pm["A"]
    std, myA = {}, {}
    for f in sorted(set(f for f, _, _ in MODELS)):
        fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[f]) if f >= 0 else sites.split.values == "train"
        mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
        std[f] = ((raw - mu) / sd).astype(np.float32)
        use = fit & (covm.sum(1) >= 2)
        torch.manual_seed(777)
        Xa = torch.as_tensor(((F[use] - mu) / sd).astype(np.float32), device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
        avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
        opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
        for ep in range(30):
            perm = torch.randperm(len(ya), device=dev)
            for st in range(0, len(ya), 1024):
                bb = perm[st:st + 1024]; loss = ((avg(Xa[bb])[:, 0] - ya[bb]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        avg.eval()
        with torch.no_grad():
            myA[f] = avg(torch.as_tensor(std[f], device=dev))[:, 0].double().cpu().numpy()
        del Xa, ya
        print("fold", f, "my average part", np.round(myA[f], 3), flush=True)

    nm = len(MODELS)
    keys = ["gain_cry", "gain_cry_myavg", "dchg_can", "dev_cry_alt", "dev_can_ref"]
    nmo = {k: np.zeros(nm) for k in keys}; nmo_tr8 = {k: np.zeros(nm) for k in keys}
    IGct = {k: np.zeros((nm, NR)) for k in ("gain_cry", "dchg_can", "dev_cry_alt")}
    MAN = {k: np.zeros((nm, NR)) for k in ("gain_cry", "dchg_can")}
    sys_neu_lowest = {k: np.zeros(nm, bool) for k in ("gain_cry", "dchg_can")}
    cmp_theirs = []
    tgt_idx = {t: i for i, t in enumerate(pm["targets"])}
    folds = np.array([f for f, _, _ in MODELS]); seeds = np.array([q for _, q, _ in MODELS])
    for mi, (f, seed, fn) in enumerate(MODELS):
        model = Deviation("film", 384, 712, len(ct), n_sys, sys_idx).to(dev)
        model.load_state_dict(torch.load(R2 / "runs" / fn, map_location=dev)); model.eval()
        fs = torch.as_tensor(std[f], device=dev)
        A_t = their_A[mi]; A_m = myA[f]
        with torch.no_grad():
            D = model(fs, X_all).double()  # [4, 160]
        m = D[:, trm].mean(1)
        Dc = (D - m[:, None]).cpu().numpy()
        sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
        vals = {"gain_cry": sig(A_t[3] + Dc[3]) - sig(A_t[2] + Dc[2]), "gain_cry_myavg": sig(A_m[3] + Dc[3]) - sig(A_m[2] + Dc[2]),
                "dchg_can": Dc[1] - Dc[0], "dev_cry_alt": Dc[3], "dev_can_ref": Dc[0]}
        for k, v in vals.items():
            nmo[k][mi] = v[neu_all].mean() - v[oth].mean(); nmo_tr8[k][mi] = v[neu_tr].mean() - v[oth].mean()
        for k in ("gain_cry", "dchg_can"):
            sv = vals[k][145:]; sys_neu_lowest[k][mi] = int(np.argmin(sv)) == systems.index("neuron")
        cmp_theirs.append([float(np.abs(vals["dchg_can"] - pm["T_val"][mi, tgt_idx["dchg_can"]]).max()),
                           float(np.abs(vals["gain_cry"] - pm["T_val"][mi, tgt_idx["gain_cry"]]).max())])
        mt = m.float()
        At = torch.as_tensor(A_t, device=dev, dtype=torch.float32)
        def targets(Dx):
            Dcx = Dx - mt[:, None]
            return {"gain_cry": torch.sigmoid(At[3] + Dcx[3]) - torch.sigmoid(At[2] + Dcx[2]),
                    "dchg_can": Dcx[1] - Dcx[0], "dev_cry_alt": Dcx[3]}
        acc = {k: torch.zeros(145, 712, device=dev, dtype=torch.float64) for k in IGct}
        for a in (np.arange(STEPS) + 0.5) / STEPS:
            Xp = (bt + float(a) * (X145 - bt)).detach().requires_grad_(True)
            T = targets(model(fs, Xp))
            for k in IGct:
                gk, = torch.autograd.grad(T[k].sum(), Xp, retain_graph=True)
                acc[k] += gk.double() / STEPS
        for k in IGct:
            IG = ((X145 - bt).double() * acc[k]).cpu().numpy()
            v = IG[neu_all].mean(0) - IG[trn].mean(0)
            IGct[k][mi] = v[:NR] + v[NR:]
        xs = X_all[sn:sn + 1].detach().clone().requires_grad_(True)
        Ts = targets(model(fs, xs))
        for k in MAN:
            gk, = torch.autograd.grad(Ts[k].sum(), xs, retain_graph=True)
            v = (gk * xs).detach().double().cpu().numpy()[0]
            MAN[k][mi] = v[:NR] + v[NR:]
        print(f"model {mi + 1}/{nm} done", flush=True)

    f0 = folds == 0; h1 = f0 & (seeds <= 10); h2 = f0 & (seeds > 10)
    def summ(x):
        return {"mean": float(x.mean()), "sd": float(x.std()), "frac_neg": float((x < 0).mean()), "frac_neg_fold0": float((x[f0] < 0).mean()),
                "frac_neg_seen": float((x[~f0] < 0).mean()), "fold0_mean": float(x[f0].mean())}
    res["max_abs_diff_vs_their_T_val"] = {"dchg_can": float(max(c[0] for c in cmp_theirs)), "gain_cry": float(max(c[1] for c in cmp_theirs))}
    res["neuron10_minus_other"] = {k: summ(v) for k, v in nmo.items()}
    res["neuron8train_minus_other"] = {k: summ(v) for k, v in nmo_tr8.items()}
    res["system_row_neuron_lowest_frac"] = {k: float(v.mean()) for k, v in sys_neu_lowest.items()}
    att = {}
    for name, U in [("ig_ct_" + k, v) for k, v in IGct.items()] + [("man_sys_" + k, v) for k, v in MAN.items()]:
        ens = U.mean(0)
        rk_abs_models = np.array([rank_desc(np.abs(U[i]), iN1) for i in range(nm)])
        top = np.argsort(-np.abs(ens))[:5]
        att[name] = {"NOVA1_rank_signed_ens": rank_desc(ens, iN1), "NOVA1_rank_abs_ens": rank_desc(np.abs(ens), iN1),
                     "NOVA2_rank_abs_ens": rank_desc(np.abs(ens), iN2),
                     "NOVA1_frac_models_negative": float((U[:, iN1] < 0).mean()),
                     "NOVA1_rank_abs_per_model_median": float(np.median(rk_abs_models)),
                     "NOVA1_value": float(ens[iN1]), "total": float(U.sum(1).mean()), "total_frac_neg": float((U.sum(1) < 0).mean()),
                     "NOVA1_share_of_total": float(ens[iN1] / U.sum(1).mean()),
                     "half_spearman_fold0": float(spearmanr(U[h1].mean(0), U[h2].mean(0))[0]),
                     "half_pearson_fold0": float(np.corrcoef(U[h1].mean(0), U[h2].mean(0))[0, 1]),
                     "top5_abs": [(rbp[j], float(ens[j])) for j in top]}
    # compare with theirs (per model, ig_ct for gain_cry)
    IGt = (pm["X_all"].astype(np.float64) - pm["base"].astype(np.float64))[None] * pm["grad_path"][:, tgt_idx["gain_cry"]].astype(np.float64)
    vt = IGt[:, neu_all].mean(1) - IGt[:, trn].mean(1); vt = vt[:, :NR] + vt[:, NR:]
    att["corr_my_vs_their_ig_ct_gain_cry_per_model_min"] = float(min(np.corrcoef(vt[i], IGct["gain_cry"][i])[0, 1] for i in range(nm)))
    res["attributions"] = att
    print(json.dumps(res, indent=1), flush=True)

    # ---- null: own random sample of fold-0 held-out alternative donors ----
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    cand = np.nonzero((sites.split.values == "train") & np.isin(sites.chrom.values, FOLDS[0]) & (sites.type.values == "donor")
                      & (pooled >= EPS) & (pooled <= 1 - EPS) & (covm.sum(1) >= 2) & (sites.gene.values != "ENSG00000078018"))[0]
    rng = np.random.default_rng(424242); idx = np.sort(rng.choice(cand, args.nnull, replace=False))
    fit0 = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu0, sd0 = F[fit0].mean(0), F[fit0].std(0) + 1e-6
    Fs = torch.as_tensor(((F[idx] - mu0) / sd0).astype(np.float32), device=dev)
    ens_null = np.zeros((args.nnull, NR)); per_seed_val = np.zeros((20, args.nnull)); check_err = []
    for seed in range(1, 21):
        model = Deviation("film", 384, 712, len(ct), n_sys, sys_idx).to(dev)
        model.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); model.eval()
        w = model.w.weight[0].detach().double()
        with torch.no_grad():
            h = model.site(Fs).double()
        # Jbar of the cond network output (gamma, beta) along the path, per cell type
        Jb = torch.zeros(145, 64, 712, device=dev, dtype=torch.float64)
        for a in (np.arange(STEPS) + 0.5) / STEPS:
            Xp = bt + float(a) * (X145 - bt)
            J = torch.autograd.functional.jacobian(lambda x: model.cond(x).sum(0), Xp, vectorize=True)  # [64, 145, 712]
            Jb += J.permute(1, 0, 2).double() / STEPS
        dX = (X145 - bt).double()
        Mg = Jb[:, :32] * w[None, :, None] * dX[:, None, :]  # gamma part [145, 32, 712]
        Mb = (Jb[:, 32:] * w[None, :, None]).sum(1) * dX  # beta part [145, 712]
        Qg = Mg[neu_all].mean(0) - Mg[trn].mean(0); Qb = Mb[neu_all].mean(0) - Mb[trn].mean(0)
        A = (h @ Qg + Qb[None]).cpu().numpy()  # [n, 712]
        Ar = A[:, :NR] + A[:, NR:]
        ens_null += Ar / 20; per_seed_val[seed - 1] = Ar.sum(1)
        if seed == 1:  # direct autograd for 3 sites
            for k in range(3):
                acc = torch.zeros(145, 712, device=dev, dtype=torch.float64)
                for a in (np.arange(STEPS) + 0.5) / STEPS:
                    Xp = (bt + float(a) * (X145 - bt)).detach().requires_grad_(True)
                    Dk = model(Fs[k:k + 1], Xp)[0]
                    gk, = torch.autograd.grad(Dk.sum(), Xp); acc += gk.double() / STEPS
                IG = (dX * acc).cpu().numpy(); v = IG[neu_all].mean(0) - IG[trn].mean(0)
                check_err.append(float(np.abs(v - A[k]).max()))
        print("null seed", seed, flush=True)
    rk_abs = np.array([rank_desc(np.abs(ens_null[i]), iN1) for i in range(args.nnull)])
    rk_sg = np.array([rank_desc(ens_null[i], iN1) for i in range(args.nnull)])
    val = ens_null.sum(1)
    sv_unc = np.linalg.svd(ens_null, compute_uv=False) ** 2; sv_unc /= sv_unc.sum()
    P = ens_null / (np.abs(ens_null).sum(1, keepdims=True) + 1e-300) * np.sign(val)[:, None]
    sv_norm = np.linalg.svd(P, compute_uv=False) ** 2; sv_norm /= sv_norm.sum()
    Pc = P - P.mean(0)
    sv_normc = np.linalg.svd(Pc, compute_uv=False) ** 2; sv_normc /= sv_normc.sum()
    res["null"] = {"n_candidates": int(len(cand)), "n_sites": int(args.nnull), "closed_form_vs_autograd_max_err": max(check_err),
                   "frac_NOVA1_rank1_abs": float((rk_abs == 1).mean()), "frac_NOVA1_top10_abs": float((rk_abs <= 10).mean()),
                   "NOVA1_signed_rank_median_pos_sites": float(np.median(rk_sg[val > 0])), "NOVA1_signed_rank_median_neg_sites": float(np.median(rk_sg[val < 0])),
                   "frac_sites_positive": float((val > 0).mean()),
                   "svd_top1_uncentred_raw": float(sv_unc[0]), "svd_top3_uncentred_raw": float(sv_unc[:3].sum()),
                   "svd_top1_normalized_signaligned_uncentred": float(sv_norm[0]),
                   "svd_top1_normalized_signaligned_centred": float(sv_normc[0]), "svd_top3_normalized_signaligned_centred": float(sv_normc[:3].sum()),
                   "abs_value_median": float(np.median(np.abs(val))),
                   "seed_sign_consistency_median": float(np.median((np.sign(per_seed_val) == np.sign(val)[None]).mean(0)))}
    print(json.dumps(res["null"], indent=1), flush=True)
    (OUT / "verify_map2_model.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
