#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T (manuscript Fig. 5h-i), part 1: per-model targets and condition gradients.

Models (35): fold-0 FiLM deviation parts seeds 1-20 (tag v2; chr2 never seen in training), folds 1-4 seeds 1-3 (v2;
chr2 seen), final models seeds 1-3 (final2; chr2 seen). Each model gets the site features of its own fold
standardization and an average part (MLP from site features to the observed mean logit usage) fitted per fold on that
fold's training sites, as in case_map2_ensemble.py.

Site-allele pairs: canonical donor 209,696,350 and cryptic donor 209,696,349, each on reference and alternative
sequence (+-5,300 nt window centred on the site, variant base set to T), features from the frozen round-1 trunk.

Conditions (160 rows): the 145 cell-type condition vectors [system z, cell-type z minus system z] and the 15 system
rows [system z, 0]. Base for integrated gradients: mean condition vector of the 117 training cell types.

Targets (per condition x):
  linear in the deviation (logit scale), centred by the mean over the 117 training cell types:
    dev_cry_alt   [h_cry,alt, 1] . g(x)                    centred deviation of the cryptic donor on the alternative allele
    dev_can_ref   [h_can,ref, 1] . g(x)                    centred deviation of the canonical donor on the reference (observed site)
    dchg_cry      [h_cry,alt - h_cry,ref, 0] . g(x)        variant-induced change of the cryptic donor's deviation
    dchg_can      [h_can,alt - h_can,ref, 0] . g(x)        variant-induced change of the canonical donor's deviation
  usage scale (manuscript-style delta score), usage = sigmoid(average part + centred deviation):
    gain_cry      usage(cry, alt) - usage(cry, ref)
    loss_can      usage(can, ref) - usage(can, alt)
The centring constants are held fixed when differentiating (gradients are with respect to the condition of the
evaluated cell type only).

Saved per model: target values at the 160 conditions and at the base, local gradients dT/dx at each condition,
path-averaged gradients (64-step midpoint integrated gradients from the base) at each condition, site vectors, average
part outputs, g values, integrated-gradient completeness errors.
Output: R2/explain/map2_model/per_model.npz, per_model_meta.json
Usage: python explain_map2_model.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, FOLDS, R2, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
from attrib_lib import load_film, g_fn  # noqa: E402

CHROM, VPOS, REF, ALT, CAN, CRY = "chr2", 209696351, "G", "T", 209696350, 209696349
CAN_ROW = 51753  # sites.tsv row of the canonical donor
OUT = R2 / "explain/map2_model"
MODELS = ([(0, s, f"film_embed_fold0_seed{s}_v2.pt") for s in range(1, 21)]
          + [(f, s, f"film_embed_fold{f}_seed{s}_v2.pt") for f in (1, 2, 3, 4) for s in (1, 2, 3)]
          + [(-1, s, f"film_embed_fold-1_seed{s}_final2.pt") for s in (1, 2, 3)])
PAIRS = ["can_ref", "can_alt", "cry_ref", "cry_alt"]
LIN = {"dev_cry_alt": {"cry_alt": 1}, "dev_can_ref": {"can_ref": 1},
       "dchg_cry": {"cry_alt": 1, "cry_ref": -1}, "dchg_can": {"can_alt": 1, "can_ref": -1}}
USE = {"gain_cry": {"cry_alt": 1, "cry_ref": -1}, "loss_can": {"can_ref": 1, "can_alt": -1}}
TARGETS = list(LIN) + list(USE)
STEPS = 64


def fit_mask(sites, fold):
    chrom, split = sites.chrom.values, sites.split.values
    return (split == "train") & ~np.isin(chrom, FOLDS[fold]) if fold >= 0 else split == "train"


def average_part(Fs_use, y, dev):
    torch.manual_seed(0)
    Xa = torch.as_tensor(Fs_use, device=dev); ya = torch.as_tensor(y.astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return avg.eval()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    OUT.mkdir(parents=True, exist_ok=True)
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    assert sites.pos.values[CAN_ROW] == CAN and sites.type.values[CAN_ROW] == "donor" and sites.strand.values[CAN_ROW] == "+"
    train_ct = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); conds = list(e["conditions"]); nr = len(e["rbp_names"])
    systems = sorted(set(ct.system.values))
    Xs = np.stack([np.concatenate([e["z"][conds.index(f"system:{s}")], np.zeros(nr, np.float32)]) for s in systems])
    X_all = np.concatenate([X_cond, Xs]).astype(np.float32)  # [160, 712]
    base = X_cond[train_ct].mean(0)
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    with np.errstate(all="ignore"):
        offset = np.nanmean(np.where(covm, L, np.nan), 1)

    # raw trunk features (no standardization) for the four site-allele pairs, fp32; plus a check against the stored
    # features of the canonical donor (stored ones were computed in bf16 from gene-level windows)
    g = Genome({CHROM})
    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        assert "ACGTN"[w[VPOS - site + WIN]] == REF
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    W = np.stack([win(CAN, False), win(CAN, True), win(CRY, False), win(CRY, True)])
    trunk = TrunkFeatures(0, np.zeros(384, np.float32), np.ones(384, np.float32)).to(dev).eval()
    with torch.no_grad():
        raw = trunk(torch.as_tensor(W, device=dev)).float().cpu().numpy().astype(np.float64)  # [4, 384]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw_bf = trunk(torch.as_tensor(W[:1], device=dev)).float().cpu().numpy()
    chk = {"corr_fp32_vs_stored": float(np.corrcoef(raw[0], F[CAN_ROW])[0, 1]),
           "corr_bf16_vs_stored": float(np.corrcoef(raw_bf[0], F[CAN_ROW])[0, 1]),
           "max_abs_diff_fp32_vs_stored": float(np.abs(raw[0] - F[CAN_ROW]).max()),
           "mean_abs_stored": float(np.abs(F[CAN_ROW]).mean()),
           "alt_vs_ref_feature_change_can": float(np.abs(raw[1] - raw[0]).mean()),
           "alt_vs_ref_feature_change_cry": float(np.abs(raw[3] - raw[2]).mean())}
    print("feature check", json.dumps(chk), flush=True)

    X = torch.as_tensor(X_all, device=dev); b = torch.as_tensor(base, device=dev).reshape(1, -1)
    n_c = X.shape[0]
    trm = torch.as_tensor(np.concatenate([train_ct, np.zeros(n_c - len(train_ct), bool)]), device=dev)  # training cell types among the 160 rows
    folds = sorted(set(f for f, _, _ in MODELS))
    std, avg_out, avg_check = {}, {}, {}
    for f in folds:
        fit = fit_mask(sites, f)
        mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
        use = fit & (covm.sum(1) >= 2)
        avg = average_part(((F[use] - mu) / sd).astype(np.float32), offset[use], dev)
        Fs4 = ((raw - mu) / sd).astype(np.float32)
        with torch.no_grad():
            a4 = avg(torch.as_tensor(Fs4, device=dev))[:, 0].cpu().numpy().astype(np.float64)
            a_st = float(avg(torch.as_tensor(((F[CAN_ROW:CAN_ROW + 1] - mu) / sd).astype(np.float32), device=dev))[0, 0])
        std[f] = (mu, sd, Fs4); avg_out[f] = a4
        avg_check[f] = {"avg_can_ref_trunk": float(a4[0]), "avg_can_ref_stored_features": a_st, "observed_offset_can": float(offset[CAN_ROW])}
        print(f"fold {f}: average part (logit) can_ref {a4[0]:+.3f} can_alt {a4[1]:+.3f} cry_ref {a4[2]:+.3f} cry_alt {a4[3]:+.3f}; "
              f"stored-feature can_ref {a_st:+.3f}; observed offset can {offset[CAN_ROW]:+.3f}", flush=True)

    nT, nm = len(TARGETS), len(MODELS)
    T_val = np.zeros((nm, nT, n_c)); T_base = np.zeros((nm, nT))
    grad_loc = np.zeros((nm, nT, n_c, X_all.shape[1]), np.float32); grad_path = np.zeros_like(grad_loc)
    Hs = np.zeros((nm, 4, 33)); As = np.zeros((nm, 4)); Gs = np.zeros((nm, n_c, 33)); comp = np.zeros((nm, nT, 2))
    D_can_stored_check = []
    for mi, (f, seed, fn) in enumerate(MODELS):
        model = load_film(R2 / "runs" / fn, 384, X_all.shape[1], len(ct), n_sys, sys_idx, dev)
        gf = g_fn(model)
        jac = torch.func.vmap(torch.func.jacrev(gf))
        Fs4 = torch.as_tensor(std[f][2], device=dev)
        with torch.no_grad():
            h = model.site(Fs4).double()
            H = torch.cat([h, torch.ones_like(h[:, :1])], 1)  # [4, 33]
            G = gf(X).double(); Gb = gf(b).double()[0]
            if f == 0:  # stored prediction of the canonical donor (stored features) vs this pipeline
                mu, sd = std[f][0], std[f][1]
                hs = model.site(torch.as_tensor(((F[CAN_ROW:CAN_ROW + 1] - mu) / sd).astype(np.float32), device=dev)).double()
                Dst = (torch.cat([hs, torch.ones_like(hs[:, :1])], 1) @ G[:145].T)[0].cpu().numpy()
                idx = np.load(R2 / "runs" / fn.replace(".pt", "_idx.npy")); pred = np.load(R2 / "runs" / fn.replace(".pt", "_pred.npy"))
                k = int(np.nonzero(idx == CAN_ROW)[0][0])
                D_can_stored_check.append(float(np.abs(Dst - pred[k].astype(np.float64)).max()))
        J = jac(X).detach().double()  # [160, 33, 712]
        A = torch.as_tensor(avg_out[f], device=dev)
        Dp = H @ G.T  # [4, 160]
        m = Dp[:, trm].mean(1)  # [4] centring constants
        P = {p: i for i, p in enumerate(PAIRS)}
        # values and local gradients
        for ti, t in enumerate(TARGETS):
            if t in LIN:
                u = sum(c * H[P[p]] for p, c in LIN[t].items())  # differences have 0 in the last (beta) entry
                T_val[mi, ti] = (u @ G.T - (u @ G.T)[trm].mean()).cpu().numpy()
                T_base[mi, ti] = float(u @ Gb - (u @ G.T)[trm].mean())
                grad_loc[mi, ti] = torch.einsum("k,ckr->cr", u, J).cpu().numpy()
            else:
                val = torch.zeros(n_c, device=dev, dtype=torch.float64); vb = 0.0; gl = torch.zeros(n_c, X.shape[1], device=dev, dtype=torch.float64)
                for p, c in USE[t].items():
                    s_ = P[p]; z_ = A[s_] + Dp[s_] - m[s_]; sg = torch.sigmoid(z_)
                    val += c * sg; vb += c * float(torch.sigmoid(A[s_] + H[s_] @ Gb - m[s_]))
                    gl += c * (sg * (1 - sg))[:, None] * torch.einsum("k,ckr->cr", H[s_], J)
                T_val[mi, ti] = val.cpu().numpy(); T_base[mi, ti] = vb; grad_loc[mi, ti] = gl.cpu().numpy()
        # path-averaged gradients (integrated gradients from the base)
        acc = torch.zeros(nT, n_c, X.shape[1], device=dev, dtype=torch.float64)
        for a in (np.arange(STEPS) + 0.5) / STEPS:
            Xa = b + float(a) * (X - b)
            with torch.no_grad():
                Ga = gf(Xa).double()
            Ja = jac(Xa).detach().double()
            Da = H @ Ga.T
            for ti, t in enumerate(TARGETS):
                if t in LIN:
                    u = sum(c * H[P[p]] for p, c in LIN[t].items())
                    acc[ti] += torch.einsum("k,ckr->cr", u, Ja) / STEPS
                else:
                    for p, c in USE[t].items():
                        s_ = P[p]; sg = torch.sigmoid(A[s_] + Da[s_] - m[s_])
                        acc[ti] += c * (sg * (1 - sg))[:, None] * torch.einsum("k,ckr->cr", H[s_], Ja) / STEPS
        grad_path[mi] = acc.cpu().numpy()
        ig_sum = ((X - b)[None].double() * acc).sum(-1).cpu().numpy()  # [nT, 160]
        for ti in range(nT):
            err = np.abs(ig_sum[ti] - (T_val[mi, ti] - T_base[mi, ti]))
            comp[mi, ti] = [err.max(), np.abs(T_val[mi, ti] - T_base[mi, ti]).mean()]
        Hs[mi] = H.cpu().numpy(); As[mi] = avg_out[f]; Gs[mi] = G.cpu().numpy()
        print(f"model {mi + 1}/{nm} fold {f} seed {seed}: IG completeness max error {comp[mi, :, 0].max():.2e} "
              f"(mean |T - T_base| {comp[mi, :, 1].mean():.3f})", flush=True)
    np.savez_compressed(OUT / "per_model.npz", T_val=T_val, T_base=T_base, grad_loc=grad_loc, grad_path=grad_path, H=Hs, A=As,
                        G=Gs, completeness=comp, X_all=X_all, base=base, targets=np.array(TARGETS),
                        models=np.array([fn for _, _, fn in MODELS]), folds=np.array([f for f, _, _ in MODELS]),
                        seeds=np.array([s for _, s, _ in MODELS]), raw_features=raw)
    meta = {"feature_check": chk, "average_part_check": {str(k): v for k, v in avg_check.items()},
            "fold0_stored_vs_pipeline_D_can_ref_max_abs_diff": D_can_stored_check,
            "completeness_max_error_by_target": {t: float(comp[:, i, 0].max()) for i, t in enumerate(TARGETS)},
            "completeness_mean_abs_T_minus_base_by_target": {t: float(comp[:, i, 1].mean()) for i, t in enumerate(TARGETS)},
            "conditions": [str(c) for c in ct.cell_type] + [f"system:{s}" for s in systems], "steps": STEPS}
    (OUT / "per_model_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "conditions"}, indent=1))


if __name__ == "__main__":
    main()
