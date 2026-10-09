#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T, part 3: is the MAP2 attribution site-specific? Null from random fold-0 held-out sites.

Sites: 2,000 random alternative donor sites on the fold-0 held-out chromosomes (chr2, chr13, chr20; pooled usage over
training cell types within [0.02, 0.98], >= 2 training cell types with >= 30 spanning reads; MAP2 excluded).
Models: the 20 fold-0 FiLM deviation parts (seeds 1-20). Every attribution of a target that is linear in the site
vector u is u @ Q, with a per-model matrix Q [33, units] (closed form):
  ig_ct    centred integrated gradients at the neuron cell types (64 steps from the mean training condition)
  man_sys  manuscript gradient x input at the system row "system:neuron"
  man_ct   manuscript gradient x input averaged over the neuron cell-type rows
Units: RBPs (system + cell-type entries), Ward modules (80/40/20/10/5), principal directions of RBP z (PC1-20, rest).
Targets: null sites: centred deviation in neuron cell types (u = [h_i, 1]); pair-difference null for the variant-type
targets: u = [h_i - h_j, 0] for 2,000 random pairs. MAP2 (same Q matrices): dev_cry_alt, dev_can_ref, dchg_cry, dchg_can,
and the usage-scale targets gain_cry / loss_can linearized as u = sum sign * sigmoid'(at the mean training condition) * h.
Statistics per site: neuron target value (sum of ig_ct), seed sign consistency, NOVA1/NOVA2 rank, half-ensemble Spearman
(seeds 1-10 vs 11-20) at each level, top principal direction and its sign consistency; for MAP2, percentiles of
each statistic and of each RBP's sign-aligned normalized attribution among null sites.
Output: R2/explain/map2_model/null.json, null_sites.tsv, null_per_model.npz (fold-0 per-model attributions, ig_ct and man_sys)
Usage: python explain_map2_model_null.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, FOLDS, R2, MIN_MEAN, EPS  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, local_jacobian, ig_matrices, g_fn  # noqa: E402

OUT = R2 / "explain/map2_model"
NR, NPC, KS = 356, 20, (80, 40, 20, 10, 5)
MAP2 = "ENSG00000078018"


def rowwise_spearman(A, B):
    ra = np.apply_along_axis(rankdata, 1, A); rb = np.apply_along_axis(rankdata, 1, B)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1) + 1e-300)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values; neu = np.nonzero(ct.system.values == "neuron")[0]; trn = np.nonzero(train)[0]
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = [str(x) for x in e["rbp_names"]]; conds = list(e["conditions"])
    iN1, iN2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    x_sn = np.concatenate([e["z"][conds.index("system:neuron")], np.zeros(NR, np.float32)]).astype(np.float32)
    base = X_cond[train].mean(0)
    # sites
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    cand = np.nonzero((sites.split.values == "train") & np.isin(sites.chrom.values, FOLDS[0]) & (sites.type.values == "donor")
                      & (pooled >= EPS) & (pooled <= 1 - EPS) & (covm.sum(1) >= 2) & (sites.gene.values != MAP2))[0]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(cand, min(args.n, len(cand)), replace=False))
    pairs = rng.choice(len(idx), (args.n, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    print(f"candidate sites {len(cand)}, sampled {len(idx)}, pairs {len(pairs)}", flush=True)
    Fs = standardized_features(F, sites, 0)
    # units
    Z = e["z"][:len(ct)][train].astype(np.float64)
    Lk = linkage(Z.T, "ward"); modules = {k: fcluster(Lk, k, "maxclust") - 1 for k in KS}
    _, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=True)
    # MAP2 site vectors and average part outputs from part 1
    pm = np.load(OUT / "per_model.npz", allow_pickle=True)
    f0m = np.nonzero(pm["folds"] == 0)[0]; assert list(pm["seeds"][f0m]) == list(range(1, 21))
    Hm, Am, Gm = pm["H"][f0m], pm["A"][f0m], pm["G"][f0m]  # [20, 4, 33], [20, 4], [20, 160, 33]
    tr160 = np.concatenate([train, np.zeros(15, bool)])
    methods = ("ig_ct", "man_sys", "man_ct")
    nm = 20
    res_null = {m: {"rbp": np.zeros((nm, len(idx), NR)), "pc": np.zeros((nm, len(idx), NPC + 1)),
                    "pair_rbp": np.zeros((nm, len(pairs), NR)), "pair_pc": np.zeros((nm, len(pairs), NPC + 1))} for m in methods}
    map2_t = ["dev_cry_alt", "dev_can_ref", "dchg_cry", "dchg_can", "gain_cry_lin", "loss_can_lin"]
    res_map2 = {m: {"rbp": np.zeros((nm, len(map2_t), NR)), "pc": np.zeros((nm, len(map2_t), NPC + 1))} for m in methods}
    dev_null = np.zeros((nm, len(idx)))
    Xt = np.concatenate([X_cond, x_sn[None]]).astype(np.float32)  # 146 rows; last = system:neuron
    for mi in range(nm):
        seed = mi + 1
        model = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], len(ct), n_sys, sys_idx, dev)
        H = site_h(model, Fs, idx, dev)  # [n, 33]
        J = local_jacobian(model, Xt, dev)  # [146, 33, 712]
        M = ig_matrices(model, X_cond, base, dev, steps=64)  # [145, 33, 712]
        # Jbar per condition for the principal-direction level: M = (x - b) * Jbar  ->  recompute Jbar directly
        g_steps = 64
        Xc = torch.as_tensor(X_cond, device=dev); bb = torch.as_tensor(base, device=dev)[None]
        g = g_fn(model); jac = torch.func.vmap(torch.func.jacrev(g))
        Jbar = torch.zeros(X_cond.shape[0], 33, X_cond.shape[1], device=dev, dtype=torch.float64)
        for a in (np.arange(g_steps) + 0.5) / g_steps:
            Jbar += jac(bb + float(a) * (Xc - bb)).detach().double() / g_steps
        Jbar = Jbar.cpu().numpy()
        assert np.abs((X_cond - base)[:, None, :] * Jbar - M).max() < 1e-5
        # Q matrices [33, 712]
        Q = {"ig_ct": M[neu].mean(0) - M[trn].mean(0),
             "man_sys": J[-1] * x_sn[None],
             "man_ct": (J[neu] * X_cond[neu][:, None, :]).mean(0)}
        # principal-direction Q [33, NPC+1]
        def pcq(xs, Js):
            """xs [c, 712], Js [c, 33, 712] -> [33, 356] summed over c-mean"""
            out = 0
            for blk in (slice(0, NR), slice(NR, 2 * NR)):
                px = xs[:, blk] @ Vt.T  # [c, 356]
                pj = Js[:, :, blk] @ Vt.T  # [c, 33, 356]
                out = out + (px[:, None, :] * pj).mean(0)
            return out
        Qpc = {"ig_ct": pcq((X_cond - base)[neu], Jbar[neu]) - pcq((X_cond - base)[trn], Jbar[trn]),
               "man_sys": pcq(x_sn[None], J[-1:]),
               "man_ct": pcq(X_cond[neu], J[neu])}
        Qpc = {k: np.concatenate([v[:, :NPC], v[:, NPC:].sum(1, keepdims=True)], 1) for k, v in Qpc.items()}
        Hd = np.concatenate([H[pairs[:, 0], :32] - H[pairs[:, 1], :32], np.zeros((len(pairs), 1))], 1)
        # MAP2 u vectors
        Hmi = Hm[mi]; Gi = Gm[mi]; Dp = Hmi @ Gi.T; mcen = Dp[:, tr160].mean(1)
        sg = 1 / (1 + np.exp(-(Am[mi][:, None] + Dp - mcen[:, None])))
        sp_ = (sg * (1 - sg))[:, tr160].mean(1)  # sigmoid' averaged over training cell types
        U = np.stack([Hmi[3], Hmi[0], Hmi[3] - Hmi[2], Hmi[1] - Hmi[0], sp_[3] * Hmi[3] - sp_[2] * Hmi[2], sp_[0] * Hmi[0] - sp_[1] * Hmi[1]])
        for m in methods:
            Qr = Q[m][:, :NR] + Q[m][:, NR:]
            res_null[m]["rbp"][mi] = H @ Qr; res_null[m]["pc"][mi] = H @ Qpc[m]
            res_null[m]["pair_rbp"][mi] = Hd @ Qr; res_null[m]["pair_pc"][mi] = Hd @ Qpc[m]
            res_map2[m]["rbp"][mi] = U @ Qr; res_map2[m]["pc"][mi] = U @ Qpc[m]
        dev_null[mi] = res_null["ig_ct"]["rbp"][mi].sum(1)
        print(f"seed {seed} done", flush=True)

    # consistency with part 2 (MAP2 fold-0 ig_ct ensemble for dev_cry_alt)
    chk = pd.read_csv(OUT / "ensemble_rbp_dev_cry_alt_ig_ct.tsv", sep="\t").set_index("rbp").loc[rbp, "fold0_20"].values
    consistency = float(np.corrcoef(chk, res_map2["ig_ct"]["rbp"][:, 0].mean(0))[0, 1])
    chk2 = pd.read_csv(OUT / "ensemble_rbp_gain_cry_ig_ct.tsv", sep="\t").set_index("rbp").loc[rbp, "fold0_20"].values
    lin_vs_exact_gain = float(np.corrcoef(chk2, res_map2["ig_ct"]["rbp"][:, 4].mean(0))[0, 1])
    chk3 = pd.read_csv(OUT / "ensemble_rbp_loss_can_ig_ct.tsv", sep="\t").set_index("rbp").loc[rbp, "fold0_20"].values
    lin_vs_exact_loss = float(np.corrcoef(chk3, res_map2["ig_ct"]["rbp"][:, 5].mean(0))[0, 1])
    print("consistency with part 2:", consistency, "linearized vs exact usage targets:", lin_vs_exact_gain, lin_vs_exact_loss, flush=True)

    h1, h2 = np.arange(10), np.arange(10, 20)
    def site_stats(Ar, Ap, val):
        """Ar [20, n, 356], Ap [20, n, 21], val [20, n] -> per-site statistics"""
        ens = Ar.mean(0); n = ens.shape[0]
        st = {"value": val.mean(0), "sign_consistency": (np.sign(val) == np.sign(val.mean(0))[None]).mean(0),
              "nova1_rank_signed": (ens > ens[:, [iN1]]).sum(1) + 1, "nova1_rank_abs": (np.abs(ens) > np.abs(ens[:, [iN1]])).sum(1) + 1,
              "nova2_rank_signed": (ens > ens[:, [iN2]]).sum(1) + 1, "nova2_rank_abs": (np.abs(ens) > np.abs(ens[:, [iN2]])).sum(1) + 1,
              "half_spearman_rbp": rowwise_spearman(Ar[h1].mean(0), Ar[h2].mean(0))}
        for k in KS:
            Mk = np.stack([Ar[..., modules[k] == c].sum(-1) for c in range(k)], -1)
            st[f"half_spearman_modules{k}"] = rowwise_spearman(Mk[h1].mean(0), Mk[h2].mean(0))
        st["half_spearman_pc"] = rowwise_spearman(Ap[h1, :, :NPC].mean(0), Ap[h2, :, :NPC].mean(0))
        pe = Ap[:, :, :NPC].mean(0); top = np.argmax(np.abs(pe), 1)
        st["top_pc"] = top + 1
        st["top_pc_sign_consistency"] = (np.sign(Ap[:, np.arange(n), top]) == np.sign(pe[np.arange(n), top])[None]).mean(0)
        st["pc3_share"] = pe[:, 2] / (Ap.mean(0).sum(1) + 1e-300)
        return st
    out = {"n_candidates": int(len(cand)), "n_sites": int(len(idx)), "n_pairs": int(len(pairs)),
           "check_map2_vs_part2_corr": consistency, "linearized_vs_exact_usage_targets_corr": {"gain_cry": lin_vs_exact_gain, "loss_can": lin_vs_exact_loss},
           "methods": {}}
    rows = []
    for m in methods:
        Ns = site_stats(res_null[m]["rbp"], res_null[m]["pc"], dev_null)
        pv = res_null[m]["pair_rbp"].sum(-1) if m == "ig_ct" else res_null["ig_ct"]["pair_rbp"].sum(-1)
        Ps = site_stats(res_null[m]["pair_rbp"], res_null[m]["pair_pc"], pv)
        mv = res_map2["ig_ct"]["rbp"].sum(-1)  # [20, 6] target values (centred neuron mean)
        Ms = site_stats(res_map2[m]["rbp"], res_map2[m]["pc"], mv)
        # generic attribution profile: sign-aligned, normalized ensemble profiles of the null sites
        ens = res_null[m]["rbp"].mean(0); sgn = np.sign(ens.sum(1))
        prof = ens * sgn[:, None] / (np.abs(ens).sum(1, keepdims=True) + 1e-300)
        generic = prof.mean(0)
        sv = np.linalg.svd(ens - 0, compute_uv=False) ** 2; sv /= sv.sum()
        ensp = res_null[m]["pair_rbp"].mean(0); sgnp = np.sign(ensp.sum(1))
        profp = ensp * sgnp[:, None] / (np.abs(ensp).sum(1, keepdims=True) + 1e-300)
        mres = {}
        for ti, t in enumerate(map2_t):
            ref_stats, ref_prof = (Ps, profp) if t.startswith(("dchg", "gain", "loss")) else (Ns, prof)
            same = np.sign(ref_stats["value"]) == np.sign(Ms["value"][ti])
            me = res_map2[m]["rbp"][:, ti].mean(0); ms_ = np.sign(me.sum())
            mp = me * ms_ / (np.abs(me).sum() + 1e-300)
            # per-RBP percentile of MAP2's sign-aligned normalized attribution among null sites
            pct = (ref_prof < mp[None]).mean(0)
            # site-specific part: MAP2 profile minus its projection on the generic profile; reproducibility across halves
            gen = ref_prof.mean(0)
            def resid(v):
                v = v * ms_ / (np.abs(v).sum() + 1e-300); return v - (v @ gen) / (gen @ gen) * gen
            r1, r2 = resid(res_map2[m]["rbp"][h1, ti].mean(0)), resid(res_map2[m]["rbp"][h2, ti].mean(0))
            def pctl(key, higher_is=True):
                x = ref_stats[key]; v = Ms[key][ti]
                return {"map2": float(v), "null_median": float(np.median(x)), "null_p10_p90": [float(np.percentile(x, 10)), float(np.percentile(x, 90))],
                        "map2_percentile": float((x < v).mean()), "null_median_same_sign_sites": float(np.median(x[same])) if same.any() else None,
                        "map2_percentile_same_sign_sites": float((x[same] < v).mean()) if same.any() else None}
            mres[t] = {"target_value_neuron_centred": pctl("value"),
                       "abs_target_value_percentile": float((np.abs(ref_stats["value"]) < abs(Ms["value"][ti])).mean()),
                       "sign_consistency": pctl("sign_consistency"),
                       "nova1_rank_signed": pctl("nova1_rank_signed"), "nova1_rank_abs": pctl("nova1_rank_abs"),
                       "nova2_rank_abs": pctl("nova2_rank_abs"),
                       "half_spearman_rbp": pctl("half_spearman_rbp"),
                       **{f"half_spearman_modules{k}": pctl(f"half_spearman_modules{k}") for k in KS},
                       "half_spearman_pc": pctl("half_spearman_pc"),
                       "top_pc": int(Ms["top_pc"][ti]), "null_frac_top_pc_equal": float((ref_stats["top_pc"] == Ms["top_pc"][ti]).mean()),
                       "top_pc_sign_consistency": pctl("top_pc_sign_consistency"),
                       "corr_map2_profile_with_generic_profile": float(np.corrcoef(mp, gen)[0, 1]),
                       "null_corr_with_generic_profile_median": float(np.median([np.corrcoef(p, gen)[0, 1] for p in ref_prof[:500]])),
                       "residual_profile_half_spearman": float(spearmanr(r1, r2)[0]),
                       "rbps_map2_above_99_5pct": [(rbp[j], float(pct[j])) for j in np.nonzero(pct > 0.995)[0]],
                       "rbps_map2_below_0_5pct": [(rbp[j], float(pct[j])) for j in np.nonzero(pct < 0.005)[0]],
                       "nova1_profile_percentile": float(pct[iN1]), "nova2_profile_percentile": float(pct[iN2]),
                       "top10_map2_sign_aligned": [rbp[j] for j in np.argsort(-mp)[:10]], "top10_generic": [rbp[j] for j in np.argsort(-gen)[:10]]}
        def dist(x):
            return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)), "mean": float(np.mean(x))}
        neg, pos = Ns["value"] < 0, Ns["value"] > 0
        out["methods"][m] = {
            "null_sites": {"nova1_rank_signed_negative_value_sites": dist(Ns["nova1_rank_signed"][neg]), "nova1_rank_signed_positive_value_sites": dist(Ns["nova1_rank_signed"][pos]),
                           "nova1_rank_abs": dist(Ns["nova1_rank_abs"]), "frac_nova1_top10_abs": float((Ns["nova1_rank_abs"] <= 10).mean()),
                           "frac_nova1_rank1_abs": float((Ns["nova1_rank_abs"] == 1).mean()),
                           "nova2_rank_abs": dist(Ns["nova2_rank_abs"]),
                           "half_spearman_rbp": dist(Ns["half_spearman_rbp"]), **{f"half_spearman_modules{k}": dist(Ns[f"half_spearman_modules{k}"]) for k in KS},
                           "half_spearman_pc": dist(Ns["half_spearman_pc"]),
                           "top_pc_counts": {int(k): int(v) for k, v in zip(*np.unique(Ns["top_pc"], return_counts=True))},
                           "top_pc_sign_consistency": dist(Ns["top_pc_sign_consistency"]),
                           "value": dist(Ns["value"]), "abs_value": dist(np.abs(Ns["value"])), "sign_consistency": dist(Ns["sign_consistency"]),
                           "frac_sites_sign_consistency_ge_0.9": float((Ns["sign_consistency"] >= 0.9).mean()),
                           "profile_variance_top1_top3_components": [float(sv[0]), float(sv[:3].sum())],
                           "generic_profile_top10": [rbp[j] for j in np.argsort(-generic)[:10]],
                           "generic_profile_bottom10": [rbp[j] for j in np.argsort(generic)[:10]]},
            "pair_difference_null": {"nova1_rank_abs": dist(Ps["nova1_rank_abs"]), "frac_nova1_rank1_abs": float((Ps["nova1_rank_abs"] == 1).mean()),
                                     "half_spearman_rbp": dist(Ps["half_spearman_rbp"]), "half_spearman_pc": dist(Ps["half_spearman_pc"]),
                                     "top_pc_counts": {int(k): int(v) for k, v in zip(*np.unique(Ps["top_pc"], return_counts=True))},
                                     "abs_value": dist(np.abs(Ps["value"])), "sign_consistency": dist(Ps["sign_consistency"])},
            "map2": mres}
        if m == "ig_ct":
            for k in range(len(idx)):
                rows.append({"site": int(idx[k]), "gene": sites.gene.values[idx[k]], "chrom": sites.chrom.values[idx[k]], "pos": int(sites.pos.values[idx[k]]),
                             "neuron_value": Ns["value"][k], "sign_consistency": Ns["sign_consistency"][k], "nova1_rank_signed": int(Ns["nova1_rank_signed"][k]),
                             "nova1_rank_abs": int(Ns["nova1_rank_abs"][k]), "half_spearman_rbp": Ns["half_spearman_rbp"][k],
                             "half_spearman_modules20": Ns["half_spearman_modules20"][k], "half_spearman_modules5": Ns["half_spearman_modules5"][k],
                             "half_spearman_pc": Ns["half_spearman_pc"][k], "top_pc": int(Ns["top_pc"][k]), "top_pc_sign_consistency": Ns["top_pc_sign_consistency"][k]})
    pd.DataFrame(rows).to_csv(OUT / "null_sites.tsv", sep="\t", index=False, float_format="%.5g")
    np.savez_compressed(OUT / "null_per_model.npz", sites=idx, pairs=pairs, map2_targets=np.array(map2_t), dev_null=dev_null,
                        **{f"{m}_{k}": res_null[m][k].astype(np.float32) for m in ("ig_ct", "man_sys") for k in ("rbp", "pc", "pair_rbp", "pair_pc")},
                        **{f"map2_{m}_{k}": res_map2[m][k] for m in ("ig_ct", "man_sys") for k in ("rbp", "pc")})
    (OUT / "null.json").write_text(json.dumps(out, indent=1))
    # compact print
    print(json.dumps({k: out[k] for k in ("n_candidates", "n_sites", "n_pairs", "check_map2_vs_part2_corr", "linearized_vs_exact_usage_targets_corr")}))
    for m in methods:
        ns = out["methods"][m]["null_sites"]
        print(f"== {m}: null sites: NOVA1 abs rank median {ns['nova1_rank_abs']['median']}, frac rank1 {ns['frac_nova1_rank1_abs']:.2f}, frac top10 {ns['frac_nova1_top10_abs']:.2f}; "
              f"signed rank at negative sites median {ns['nova1_rank_signed_negative_value_sites']['median']}, positive {ns['nova1_rank_signed_positive_value_sites']['median']}; "
              f"half-sp rbp median {ns['half_spearman_rbp']['median']:.3f} mod20 {ns['half_spearman_modules20']['median']:.3f} mod5 {ns['half_spearman_modules5']['median']:.3f} pc {ns['half_spearman_pc']['median']:.3f}; "
              f"top pc {ns['top_pc_counts']}; top-pc sign {ns['top_pc_sign_consistency']['median']:.2f}; |value| median {ns['abs_value']['median']:.4f}; sign cons median {ns['sign_consistency']['median']:.2f}; "
              f"profile var top1/top3 {ns['profile_variance_top1_top3_components']}; generic top {ns['generic_profile_top10'][:6]} bottom {ns['generic_profile_bottom10'][:6]}")
        pn = out["methods"][m]["pair_difference_null"]
        print(f"   pair null: NOVA1 abs rank median {pn['nova1_rank_abs']['median']}, frac rank1 {pn['frac_nova1_rank1_abs']:.2f}, half-sp rbp {pn['half_spearman_rbp']['median']:.3f} pc {pn['half_spearman_pc']['median']:.3f}, top pc {pn['top_pc_counts']}")
        for t, r in out["methods"][m]["map2"].items():
            print(f"   MAP2 {t:12s} value {r['target_value_neuron_centred']['map2']:+.4f} (|.| pct {r['abs_target_value_percentile']:.2f}) sign {r['sign_consistency']['map2']:.2f} (pct {r['sign_consistency']['map2_percentile']:.2f}) | "
                  f"NOVA1 abs rank {r['nova1_rank_abs']['map2']:.0f} (null same-sign median {r['nova1_rank_abs']['null_median_same_sign_sites']}, pct {r['nova1_rank_abs']['map2_percentile']:.2f}) | "
                  f"half-sp rbp {r['half_spearman_rbp']['map2']:.2f} (pct {r['half_spearman_rbp']['map2_percentile']:.2f}) pc {r['half_spearman_pc']['map2']:.2f} (pct {r['half_spearman_pc']['map2_percentile']:.2f}) | "
                  f"top PC{r['top_pc']} (null same {r['null_frac_top_pc_equal']:.2f}) | corr generic {r['corr_map2_profile_with_generic_profile']:.2f} (null med {r['null_corr_with_generic_profile_median']:.2f}) | resid half-sp {r['residual_profile_half_spearman']:.2f} | "
                  f"NOVA1 profile pct {r['nova1_profile_percentile']:.3f} | >99.5 {[x[0] for x in r['rbps_map2_above_99_5pct']]} <0.5 {[x[0] for x in r['rbps_map2_below_0_5pct']]}")


if __name__ == "__main__":
    main()
