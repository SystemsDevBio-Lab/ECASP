#!/usr/bin/env python3
"""Motif grounding, model level: is the FiLM deviation part's gradient for an RBP tied to that RBP's motifs?

Models: fold-0 FiLM deviation parts, seeds 1-20 (tag v2); sites: fold-0 held-out chromosomes (chr2, chr13, chr20),
training split, alternative (pooled usage over training cell types in [0.02, 0.98], >= 30 spanning reads in total).
Per site and RBP r: the local gradient dD(i, c)/dx_c (attrib_lib.local_jacobian, closed form [h_i, 1] @ J(c)) summed
over r's system entry and cell-type-minus-system entry, averaged over all training cell types (also: over the neuron
training cell types; cell-type entry only). The gradient of the centred deviation at (i, c) is (1 - 1/n_i) times this,
a positive per-site factor, so it is left out. Per site, gradients are divided by their root mean square over the 356
RBPs (direction, not magnitude). Ensemble = mean over the 20 seeds before normalizing; halves = seeds 1-10 and 11-20.
Also the model's predicted centred deviations correlated across training cell types with each RBP's expression (raw
and with the top 10 principal components of the other RBPs removed), the model analogue of the data-level measure.
Motif tests as in explain_motif_data.py (127 x 127 motif-by-expression matrices per site type and region, double-
centred diagonal specificity, shuffled-PWM composition control, RNA-map check with literature motifs) plus seed
stability. Outputs (R2/explain/motif/): model_level.npz, model_diag.tsv, model_canonical.tsv, model_level.json
Usage: python explain_motif_model.py --gpu 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attrib_lib import standardized_features, load_film, site_h, g_values, local_jacobian, rbp_level  # noqa: E402
from explain_motif_common import (OUT, R2, COMBOS, REGION_NAMES, REGION_ROLE, base_data, site_sets, observed_deviation,  # noqa: E402
                                  masked_corr, residualized_expression, motif_groups, family_mask, diag_tests, shift_stats,
                                  canonical_tests, shuffle_z, bh, save_json)
from explain_motif_data import shuffled_for  # noqa: E402

SEEDS = list(range(1, 21))


def normalize(G):
    return G / (np.sqrt((G ** 2).mean(1, keepdims=True)) + 1e-12)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    b = base_data(); sets = site_sets(b); sites = b["sites"]; ct = b["ct"]
    idx = sets["fold0_alt"]; types = sites.type.values[idx]; nr = len(b["names"])
    tr = b["train_ct"]; neuron = tr & (ct.system.values == "neuron")
    print(f"fold-0 alternative sites: {len(idx)} (donors {(types == 'donor').sum()}); covered subset {len(sets['fold0_covered'])}", flush=True)
    Fs = standardized_features(b["F"], sites, 0)
    G_all, G_neu, G_ct, D_sum = [], [], [], 0
    for s in SEEDS:
        m = load_film(R2 / f"runs/film_embed_fold0_seed{s}_v2.pt", 384, b["X_cond"].shape[1], len(ct), b["n_sys"], b["sys_idx"], dev)
        H = site_h(m, Fs, idx, dev); J = local_jacobian(m, b["X_cond"], dev); Gv = g_values(m, b["X_cond"], dev)
        G_all.append(rbp_level(H @ J[tr].mean(0), nr).astype(np.float32))
        G_neu.append(rbp_level(H @ J[neuron].mean(0), nr).astype(np.float32))
        G_ct.append((H @ J[tr].mean(0)[:, nr:]).astype(np.float32))
        D = H @ Gv.T; D_sum = D_sum + D
        if s == 1:  # closed form vs the saved forward predictions of this run
            pi = np.load(R2 / f"runs/film_embed_fold0_seed{s}_v2_idx.npy"); pp = np.load(R2 / f"runs/film_embed_fold0_seed{s}_v2_pred.npy")
            pos = {v: k for k, v in enumerate(pi)}; sel = [k for k, v in enumerate(idx) if v in pos][:2000]
            err = float(np.abs(D[sel] - pp[[pos[idx[k]] for k in sel]].astype(np.float64)).max())
            print(f"seed 1: closed-form deviation vs saved predictions, max abs difference {err:.2e} (float16 storage)", flush=True)
        del m; torch.cuda.empty_cache()
    G_all, G_neu, G_ct = np.stack(G_all), np.stack(G_neu), np.stack(G_ct)  # [20, n, 356]
    ens = normalize(G_all.mean(0)); h1 = normalize(G_all[:10].mean(0)); h2 = normalize(G_all[10:].mean(0))
    ens_neu = normalize(G_neu.mean(0)); ens_ct = normalize(G_ct.mean(0))
    per_seed = np.stack([normalize(g) for g in G_all])
    # model-predicted deviation correlation with expression
    zt = b["z"][tr]; D = D_sum / len(SEEDS); Dt = D[:, tr]; W = np.ones_like(Dt, bool)
    Pc_raw = masked_corr(Dt - Dt.mean(1, keepdims=True), W, zt)
    Pc_res = masked_corr(Dt - Dt.mean(1, keepdims=True), W, residualized_expression(zt, range(nr), 10))

    # ---- seed stability of per-site gradients
    def site_agreement(A, B):
        A = A - A.mean(0); B = B - B.mean(0)
        return (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))
    agree_half = site_agreement(h1, h2)                                 # per RBP, across sites
    sign_half = (np.sign(h1) == np.sign(h2)).mean(0)
    pair = [site_agreement(per_seed[a], per_seed[a + 1]) for a in range(0, 20, 2)]
    agree_pair = np.median(np.stack(pair), 0)
    names = b["names"]; mi = b["midx"]; mrbps = b["mrbps"]
    print(f"per-site gradient agreement across sites, half-ensembles: median over 356 RBPs {np.median(agree_half):.3f} "
          f"(10th-90th pct {np.quantile(agree_half, 0.1):.3f}-{np.quantile(agree_half, 0.9):.3f}); single seed pairs: median {np.median(agree_pair):.3f}; "
          f"same-sign share between halves median {np.median(sign_half):.3f}", flush=True)

    # ---- model vs data on the covered fold-0 sites
    cov = sets["fold0_covered"]; pos = np.searchsorted(idx, cov); assert np.array_equal(idx[pos], cov)
    Y, Wc = observed_deviation(b, cov); C_obs = masked_corr(Y, Wc, zt)
    md_grad = site_agreement(ens[pos], C_obs); md_pred = site_agreement(Pc_raw[pos], C_obs)
    print(f"model vs data per RBP across {len(cov)} covered sites: gradient vs observed correlation median {np.median(md_grad):.3f}; "
          f"predicted vs observed correlation median {np.median(md_pred):.3f}", flush=True)

    # ---- motif tests
    dens = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[idx]).astype(np.float32)
    fam = family_mask(mrbps, dens); groups = motif_groups(dens, types); dshuf = shuffled_for(idx)
    variants = {"gradient_ensemble": ens[:, mi], "gradient_half1": h1[:, mi], "gradient_half2": h2[:, mi],
                "gradient_neuron_ensemble": ens_neu[:, mi], "gradient_celltype_entry_ensemble": ens_ct[:, mi],
                "predicted_corr_raw": Pc_raw[:, mi], "predicted_corr_residual_10pc": Pc_res[:, mi]}
    results, rows, summ = {}, [], {}
    for name, V in variants.items():
        res = diag_tests(V, groups, fam, n_perm=10000 if name in ("gradient_ensemble", "predicted_corr_raw") else 2000)
        results[name] = res
        shz = shuffle_z(V, dshuf, types, {k: res[k]["t"] for k in COMBOS}) if name in ("gradient_ensemble", "predicted_corr_raw", "gradient_half1", "gradient_half2") else None
        results[name]["shz"] = shz
        summ[name] = dict(joint={k: v for k, v in res["joint"].items() if k != "best_motif_percentile"},
                          by_region={f"{t} {REGION_NAMES[k]}": dict(mean_motif_percentile=res[(t, k)]["spec"]["mean_motif_percentile"], perm_p=res[(t, k)]["spec"]["perm_p"])
                                     for t, k in COMBOS})
        print(f"[{name}] joint best-percentile mean {res['joint']['mean_best']:.3f} (null {res['joint']['null_mean']:.3f}) p = {res['joint']['perm_p']:.4f}; "
              f"mean over combinations {res['joint']['mean_over_combinations']:.3f} (null {res['joint']['null_mean_over_combinations']:.3f}) p = {res['joint']['perm_p_mean_over_combinations']:.4f}; "
              + "; ".join(f"{t[0]}{k}: {res[(t, k)]['spec']['mean_motif_percentile']:.3f} (p {res[(t, k)]['spec']['perm_p']:.3f})" for t, k in COMBOS), flush=True)
        for t, k in COMBOS:
            r = res[(t, k)]
            for j, g in enumerate(mrbps):
                rows.append(dict(analysis=name, rbp=g, type=t, region=REGION_NAMES[k], role=REGION_ROLE[t][k], n_high=r["n_hi"][j], n_low=r["n_no"][j],
                                 mean_shift=r["diag_d"][j], t=r["diag_t"][j], p=r["diag_p"][j], motif_percentile=r["spec"]["motif_percentile"][j],
                                 expression_percentile=r["spec"]["expression_percentile"][j],
                                 shuffle_z=shz[(t, k)][0][j, j] if shz else np.nan, shuffle_mean_t=shz[(t, k)][2][j, j] if shz else np.nan))
    diag = pd.DataFrame(rows); diag["fdr"] = np.nan
    for a in diag.analysis.unique():
        diag.loc[diag.analysis == a, "fdr"] = bh(diag.loc[diag.analysis == a, "p"].values)
    # per-seed diagonal t (sign consistency)
    seed_t = np.zeros((len(SEEDS), len(COMBOS), len(mrbps)))
    for si in range(len(SEEDS)):
        V = per_seed[si][:, mi]
        for ci, key in enumerate(COMBOS):
            hi, lo = groups[key]; seed_t[si, ci] = np.diag(shift_stats(V, hi, lo)[1])
    diag.to_csv(OUT / "model_diag.tsv", sep="\t", index=False)

    # ---- criteria (model): significant (ensemble FDR < 0.05), specific, beyond composition, seed-stable
    E = diag[diag.analysis == "gradient_ensemble"].set_index(["rbp", "type", "region"])
    A1 = diag[diag.analysis == "gradient_half1"].set_index(["rbp", "type", "region"]); A2 = diag[diag.analysis == "gradient_half2"].set_index(["rbp", "type", "region"])
    E = E.join(A1[["t", "p", "shuffle_z"]], rsuffix="_h1").join(A2[["t", "p", "shuffle_z"]], rsuffix="_h2").reset_index()
    key_index = {(t, REGION_NAMES[k]): ci for ci, (t, k) in enumerate(COMBOS)}
    E["seeds_same_sign"] = [int((np.sign(seed_t[:, key_index[(r.type, r.region)], mrbps.index(r.rbp)]) == np.sign(r.t)).sum()) for r in E.itertuples()]
    E["seeds_p05_same_sign"] = [int(((np.abs(seed_t[:, key_index[(r.type, r.region)], mrbps.index(r.rbp)]) > 1.96) &
                                     (np.sign(seed_t[:, key_index[(r.type, r.region)], mrbps.index(r.rbp)]) == np.sign(r.t))).sum()) for r in E.itertuples()]
    E["sig"] = E.fdr < 0.05; E["specific"] = E.motif_percentile <= 0.05
    E["beyond_composition"] = (np.abs(E.shuffle_z) >= 2) & (np.sign(E.shuffle_z) == np.sign(E.t))
    E["seed_stable"] = (E.p_h1 < 0.05) & (E.p_h2 < 0.05) & (np.sign(E.t_h1) == np.sign(E.t)) & (np.sign(E.t_h2) == np.sign(E.t)) & (E.seeds_same_sign >= 15)
    E["passes_all"] = E.sig & E.specific & E.beyond_composition & E.seed_stable
    E.to_csv(OUT / "model_candidates.tsv", sep="\t", index=False)
    # null for the counts: mismatched motif-expression pairs through the same pipeline
    rng = np.random.default_rng(0); P = len(mrbps); cols = np.arange(P)
    R_e, R_1, R_2 = results["gradient_ensemble"], results["gradient_half1"], results["gradient_half2"]
    seed_full = None

    def counts(perm):
        keep = ~fam[perm, cols] | (perm == cols); out = []
        for key in COMBOS:
            te = R_e[key]["t"][perm, cols]; t1 = R_1[key]["t"][perm, cols]; t2 = R_2[key]["t"][perm, cols]
            pm = R_e[key]["spec"]["pm"][perm, cols]; sz = R_e["shz"][key][0][perm, cols]
            out.append(np.stack([te, t1, t2, pm, sz], 1)[keep])
        a = np.concatenate(out); a = a[np.isfinite(a).all(1)]
        te, t1, t2, pm, sz = a.T
        sig = bh(2 * norm.sf(np.abs(te))) < 0.05; spec = pm <= 0.05; beyond = (np.abs(sz) >= 2) & (np.sign(sz) == np.sign(te))
        stable = (np.abs(t1) > 1.96) & (np.abs(t2) > 1.96) & (np.sign(t1) == np.sign(te)) & (np.sign(t2) == np.sign(te))
        return np.array([sig.sum(), spec.sum(), beyond.sum(), stable.sum(), (sig & spec & beyond & stable).sum()]), len(a)
    obs, n_tests = counts(cols)
    null = np.stack([counts(rng.permutation(P))[0] for _ in range(1000)])
    cnull = {nm: dict(observed=int(obs[i]), null_mean=float(null[:, i].mean()), null_q95=float(np.quantile(null[:, i], 0.95)),
                      p=float((1 + (null[:, i] >= obs[i]).sum()) / (1 + len(null))))
             for i, nm in enumerate(["sig", "specific", "beyond_composition", "seed_stable_halves", "passes_all_without_seed_count"])}
    print("model criteria versus mismatched pairs:", cnull, flush=True)
    print("counts:", {c: int(E[c].sum()) for c in ("sig", "specific", "beyond_composition", "seed_stable", "passes_all")})
    print(E[E.passes_all][["rbp", "type", "region", "role", "n_high", "n_low", "t", "t_h1", "t_h2", "seeds_same_sign", "motif_percentile", "shuffle_z", "fdr"]]
          .sort_values("fdr").to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    # half-ensemble agreement of the diagonal
    d1 = diag[diag.analysis == "gradient_half1"].t.values; d2 = diag[diag.analysis == "gradient_half2"].t.values; ok = np.isfinite(d1) & np.isfinite(d2)
    diag_half_corr = float(np.corrcoef(d1[ok], d2[ok])[0, 1])
    full_half_corr = float(np.nanmean([np.corrcoef(np.nan_to_num(R_1[k]["t"]).ravel(), np.nan_to_num(R_2[k]["t"]).ravel())[0, 1] for k in COMBOS]))
    print(f"half-ensemble agreement: diagonal t correlation {diag_half_corr:.3f}; full 127 x 127 t-matrix correlation (mean over regions) {full_half_corr:.3f}")

    # ---- RNA-map check with literature motifs
    seq = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx]); cache = {}
    can = [canonical_tests(ens, seq, types, names, cache).assign(analysis="gradient_ensemble"),
           canonical_tests(h1, seq, types, names, cache).assign(analysis="gradient_half1"),
           canonical_tests(h2, seq, types, names, cache).assign(analysis="gradient_half2"),
           canonical_tests(ens_neu, seq, types, names, cache).assign(analysis="gradient_neuron_ensemble"),
           canonical_tests(Pc_raw, seq, types, names, cache).assign(analysis="predicted_corr_raw"),
           canonical_tests(Pc_res, seq, types, names, cache).assign(analysis="predicted_corr_residual_10pc")]
    seed_can = pd.concat([canonical_tests(per_seed[si], seq, types, names, cache)[["motif", "rbp", "type", "region", "t"]].assign(seed=SEEDS[si]) for si in range(len(SEEDS))])
    can = pd.concat(can)
    sc = seed_can.groupby(["motif", "rbp", "type", "region"]).t.agg(seeds_positive=lambda x: int((x > 0).sum()), seeds_negative=lambda x: int((x < 0).sum()),
                                                                     seeds_p05_pos=lambda x: int((x > 1.96).sum()), seeds_p05_neg=lambda x: int((x < -1.96).sum())).reset_index()
    can = can.merge(sc, on=["motif", "rbp", "type", "region"], how="left")
    can.to_csv(OUT / "model_canonical.tsv", sep="\t", index=False)
    ex = can[(can.expected != 0) & can.analysis.isin(["gradient_ensemble", "predicted_corr_raw", "predicted_corr_residual_10pc", "gradient_neuron_ensemble"])]
    print("\nRNA-map expectations (model):")
    print(ex[["analysis", "motif", "rbp", "type", "region", "expected", "t", "p", "rank_among_356_rbps", "control_z", "seeds_positive", "seeds_negative"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    key_rbps = ["NOVA1", "NOVA2", "RBFOX1", "RBFOX2", "RBFOX3", "PTBP1", "PTBP2", "ESRP1", "ESRP2", "MBNL1", "MBNL2", "CELF1", "CELF2", "CELF4", "QKI"]
    np.savez_compressed(OUT / "model_level.npz", idx=idx, names=np.array(names), ens=ens.astype(np.float32), half1=h1.astype(np.float32), half2=h2.astype(np.float32),
                        ens_neuron=ens_neu.astype(np.float32), pred_corr_raw=Pc_raw.astype(np.float32), pred_corr_res=Pc_res.astype(np.float32),
                        raw_mean_gradient=G_all.mean(0), seed_diag_t=seed_t, agree_half=agree_half, sign_half=sign_half, agree_pair=agree_pair,
                        model_vs_data_gradient=md_grad, model_vs_data_pred=md_pred,
                        **{f"{n}_{t}_{k}_t": results[n][(t, k)]["t"] for n in variants for t, k in COMBOS})
    save_json(dict(n_sites=len(idx), n_covered=len(cov), specificity=summ, criteria_counts={c: int(E[c].sum()) for c in ("sig", "specific", "beyond_composition", "seed_stable", "passes_all")},
                   criteria_null=cnull, n_tests=n_tests, passing=E[E.passes_all][["rbp", "type", "region", "t", "t_h1", "t_h2", "seeds_same_sign", "motif_percentile", "shuffle_z"]].to_dict("records"),
                   gradient_site_agreement_half=dict(median=float(np.median(agree_half)), q10=float(np.quantile(agree_half, 0.1)), q90=float(np.quantile(agree_half, 0.9)),
                                                     key={g: float(agree_half[names.index(g)]) for g in key_rbps}),
                   gradient_site_agreement_seed_pairs=dict(median=float(np.median(agree_pair)), key={g: float(agree_pair[names.index(g)]) for g in key_rbps}),
                   gradient_same_sign_share_half=dict(median=float(np.median(sign_half)), key={g: float(sign_half[names.index(g)]) for g in key_rbps}),
                   model_vs_data=dict(gradient_median=float(np.median(md_grad)), predicted_median=float(np.median(md_pred)),
                                      gradient_key={g: float(md_grad[names.index(g)]) for g in key_rbps}, predicted_key={g: float(md_pred[names.index(g)]) for g in key_rbps}),
                   diag_half_corr=diag_half_corr, full_half_corr=full_half_corr),
              OUT / "model_level.json")


if __name__ == "__main__":
    main()
