#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T, part 2: size of what is explained, RBP attributions by three methods, and stability at
RBP, co-expression module, block, principal-direction and total levels. Reads per_model.npz of explain_map2_model.py.

Targets (see explain_map2_model.py): gain_cry, loss_can (usage-scale delta scores), dev_cry_alt, dchg_cry, dchg_can,
dev_can_ref (logit-scale centred deviations).
Attribution methods (per model, 712 condition entries; RBP level = system entry + cell-type-minus-system entry):
  man_ct     manuscript method at the neuron cell-type rows: local gradient x condition input, mean over the 10 neuron types
  man_sys    manuscript method at the system row "system:neuron" (input [system z, 0])
  man_sys_z  man_sys z-scored per RBP across the 15 system rows (as displayed in Fig. 5i); RBP level only
  ig_ct      integrated gradients from the mean training condition at the neuron cell types, centred by the mean
             attribution over the 117 training cell types (sums to the neuron mean of the tissue-dependent target)
  ig_sys     integrated gradients at the system row (sums to T(system:neuron) - T(base))
  sign       system-entry gradient sign; contribution mode score p(grad>0, input>0) - p(grad<0, input<0) with the
             neuron system z as input, over models (system row) and over models x neuron cell types
Levels: RBPs (356); Ward co-expression modules of RBP z over training cell types cut at 80/40/20/10/5 clusters;
NOVA1's correlated sets (r >= 0.6/0.7/0.8); system block vs cell-type block; principal directions of RBP z over
training cell types applied to both blocks (PC1-20 and the rest); total.
Stability: half-ensemble Spearman (fold-0 seeds 1-10 vs 11-20), fold-0 vs chr2-seen models, single-model pairwise
Spearman, sign consistency of the top unit (largest |35-model mean|) over models.
Output: R2/explain/map2_model/attrib.json, target_size.json, ensemble_rbp_<target>_<method>.tsv
Usage: python explain_map2_model_attrib.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import R2, logit_u, MIN_MEAN  # noqa: E402

OUT = R2 / "explain/map2_model"
NR = 356
CAN_ROW = 51753
KS = (80, 40, 20, 10, 5)
NPC = 20


def rank_desc(v, j):
    return int((v > v[j]).sum()) + 1


def stability(U, f0, h1, h2, seen, names, rng):
    """U [models, units]."""
    nm, nu = U.shape
    ens = U.mean(0)
    top = int(np.argmax(np.abs(ens)))
    sgn = np.sign(ens[top])
    res = {"n_units": nu, "top_unit": names[top], "top_unit_ensemble_value": float(ens[top]),
           "top_unit_same_sign_all": float((np.sign(U[:, top]) == sgn).mean()),
           "top_unit_same_sign_fold0": float((np.sign(U[f0, top]) == sgn).mean()),
           "top_unit_is_top_in_single_models": float((np.argmax(np.abs(U), 1) == top).mean()),
           "top_unit_mean_over_sd": float(ens[top] / (U[:, top].std() + 1e-300))}
    if nu >= 3:
        res["spearman_half_fold0"] = float(spearmanr(U[h1].mean(0), U[h2].mean(0))[0])
        res["spearman_fold0_vs_chr2_seen"] = float(spearmanr(U[f0].mean(0), U[seen].mean(0))[0])
        pw = [spearmanr(U[i], U[j])[0] for i in range(nm) for j in range(i + 1, nm)]
        res["spearman_single_model_pairs_median"] = float(np.median(pw))
        sp = []
        for _ in range(100):
            p = rng.permutation(nm); sp.append(spearmanr(U[p[:nm // 2]].mean(0), U[p[nm // 2:]].mean(0))[0])
        res["spearman_random_halves_all35_median"] = float(np.median(sp))
        res["reproducible"] = bool(res["spearman_half_fold0"] >= 0.8 and res["top_unit_same_sign_all"] >= 0.9)
    else:
        res["reproducible"] = bool(res["top_unit_same_sign_all"] >= 0.9)
    return res


def main():
    d = np.load(OUT / "per_model.npz", allow_pickle=True)
    T_val, T_base, GL, GP, X_all, base = d["T_val"], d["T_base"], d["grad_loc"].astype(np.float64), d["grad_path"].astype(np.float64), d["X_all"].astype(np.float64), d["base"].astype(np.float64)
    targets = list(d["targets"]); folds, seeds = d["folds"], d["seeds"]; nm = len(folds)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); systems = sorted(set(ct.system.values))
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = [str(x) for x in e["rbp_names"]]
    train = ~ct.held_out.values; neu = np.nonzero(ct.system.values == "neuron")[0]
    oth = np.nonzero(train & (ct.system.values != "neuron"))[0]; trn = np.nonzero(train)[0]
    sysrow = {s: 145 + i for i, s in enumerate(systems)}; sn = sysrow["neuron"]
    f0 = folds == 0; seen = ~f0; h1 = f0 & (seeds <= 10); h2 = f0 & (seeds > 10)
    rng = np.random.default_rng(0)
    iN1, iN2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    xs_neu = X_all[sn, :NR]  # neuron system z

    # ---------- step 3: size and reproducibility of each target ----------
    A = d["A"]  # [models, 4] average part (logit): can_ref, can_alt, cry_ref, cry_alt
    indep = {"dev_cry_alt": A[:, 3], "dev_can_ref": A[:, 0], "dchg_cry": A[:, 3] - A[:, 2], "dchg_can": A[:, 1] - A[:, 0]}
    size = {}
    for ti, t in enumerate(targets):
        V = T_val[:, ti]
        if t in ("gain_cry", "loss_can"):
            ti_part = V[:, trn].mean(1); Vc = V - ti_part[:, None]
        else:
            ti_part = indep[t]; Vc = V
        neu_m = Vc[:, neu].mean(1); oth_m = Vc[:, oth].mean(1); diff = neu_m - oth_m
        sys_diff = V[:, sn] - V[:, [sysrow[s] for s in systems if s != "neuron"]].mean(1)
        sd_ct = Vc[:, trn].std(1)
        neu_rank_among_systems = []
        for m in range(nm):
            sv = V[m, [sysrow[s] for s in systems]]
            neu_rank_among_systems.append(int((sv < sv[systems.index("neuron")]).sum()) + 1)  # 1 = lowest
        def summ(x, mask=None):
            x = x if mask is None else x[mask]
            return {"mean": float(x.mean()), "sd": float(x.std()), "frac_negative": float((x < 0).mean()), "min": float(x.min()), "max": float(x.max())}
        size[t] = {"tissue_independent_part": summ(ti_part),
                   "neuron_mean_tissue_dependent": summ(neu_m),
                   "neuron_minus_other_training": summ(diff), "neuron_minus_other_training_fold0": summ(diff, f0),
                   "neuron_minus_other_training_chr2_seen": summ(diff, seen),
                   "sd_over_training_cell_types": summ(sd_ct),
                   "abs_neuron_minus_other_over_abs_tissue_independent": float(np.abs(diff.mean()) / np.abs(ti_part.mean())),
                   "neuron_minus_other_over_sd_over_cell_types": float(diff.mean() / sd_ct.mean()),
                   "system_row_neuron_minus_other_systems": summ(sys_diff),
                   "system_row_neuron_rank_among_15_systems_low_to_high": {"median": float(np.median(neu_rank_among_systems)),
                                                                           "frac_lowest": float(np.mean(np.array(neu_rank_among_systems) == 1)),
                                                                           "frac_highest": float(np.mean(np.array(neu_rank_among_systems) == 15))}}
        if t in ("gain_cry", "loss_can"):
            size[t]["per_system_mean_over_models"] = {s: float(V[:, :145][:, ct.system.values == s].mean()) for s in systems}
    # observed data for the canonical donor on the reference allele (healthy embryos)
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    Rr, Nn = z["site_reads"][:len(ct), CAN_ROW].astype(float), z["span_reads"][:len(ct), CAN_ROW].astype(float)
    Lc = logit_u(Rr, Nn); cov = (Nn >= MIN_MEAN) & train
    obs_c = Lc - Lc[cov].mean()
    nmask = cov.copy(); nmask[:] = False; nmask[neu] = True
    size["observed_canonical_donor_reference"] = {
        "pooled_usage_neuron": float(Rr[neu].sum() / Nn[neu].sum()), "pooled_usage_other_training": float(Rr[oth].sum() / Nn[oth].sum()),
        "reads_neuron": [float(Rr[neu].sum()), float(Nn[neu].sum())],
        "centred_logit_neuron_mean_covered": float(obs_c[neu][cov[neu]].mean()), "centred_logit_other_mean_covered": float(obs_c[oth][cov[oth]].mean()),
        "observed_offset_logit": float(Lc[cov].mean()), "average_part_prediction_logit_mean": float(A[:, 0].mean()),
        "predicted_dev_can_ref_neuron_mean": float(T_val[:, targets.index("dev_can_ref")][:, neu].mean())}
    (OUT / "target_size.json").write_text(json.dumps(size, indent=1))

    # ---------- step 4: attributions ----------
    def attributions(ti):
        out = {}
        out["man_ct"] = (GL[:, ti, neu] * X_all[neu][None]).mean(1)
        out["man_sys"] = GL[:, ti, sn] * X_all[sn][None]
        IG = (X_all - base)[None] * GP[:, ti]  # [models, 160, 712]
        out["ig_ct"] = IG[:, neu].mean(1) - IG[:, trn].mean(1)
        out["ig_sys"] = IG[:, sn]
        return out, IG
    def rbp_level(a):
        return a[..., :NR] + a[..., NR:]

    # co-expression modules and principal directions
    Z = e["z"][:len(ct)][train].astype(np.float64)
    Lk = linkage(Z.T, "ward")
    modules = {k: fcluster(Lk, k, "maxclust") - 1 for k in KS}
    C = np.corrcoef(Z.T)
    nova_sets = {r: np.nonzero(C[iN1] >= r)[0] for r in (0.6, 0.7, 0.8)}
    Zc = Z - Z.mean(0)
    _, S, Vt = np.linalg.svd(Zc, full_matrices=True)  # Vt [356, 356], rows = principal directions
    var = S ** 2 / (S ** 2).sum()
    pc_info = []
    sysz = np.stack([X_all[sysrow[s], :NR] for s in systems])
    for k in range(NPC):
        v = Vt[k]; sc = (sysz - base[:NR]) @ v
        if sc[systems.index("neuron")] < 0:
            v = -v; Vt[k] = v; sc = -sc
        pc_info.append({"pc": k + 1, "variance_fraction": float(var[k]),
                        "neuron_system_score": float(sc[systems.index("neuron")]),
                        "system_scores": {s: float(x) for s, x in zip(systems, sc)},
                        "top_positive_loadings": [rbp[j] for j in np.argsort(-v)[:12]],
                        "top_negative_loadings": [rbp[j] for j in np.argsort(v)[:12]],
                        "nova1_loading": float(v[iN1]), "nova1_loading_rank_abs": int((np.abs(v) > abs(v[iN1])).sum()) + 1})

    def pc_level(xs, gs):
        """xs [..., 712] inputs (relative to the chosen reference), gs [..., 712] gradients -> [..., NPC + 1]"""
        a = 0
        for blk in (slice(0, NR), slice(NR, 2 * NR)):
            a = a + (xs[..., blk] @ Vt.T) * (gs[..., blk] @ Vt.T)
        return np.concatenate([a[..., :NPC], a[..., NPC:].sum(-1, keepdims=True)], -1)

    pc_names = [f"PC{k + 1}" for k in range(NPC)] + ["rest"]
    results = {"pc_info": pc_info,
               "modules": {str(k): {"nova1_module_size": int((modules[k] == modules[k][iN1]).sum()),
                                    "nova1_module_members": [rbp[j] for j in np.nonzero(modules[k] == modules[k][iN1])[0]][:40],
                                    "nova2_same_module": bool(modules[k][iN2] == modules[k][iN1]),
                                    "sizes": sorted([int(x) for x in np.bincount(modules[k])], reverse=True)} for k in KS},
               "nova1_sets": {str(r): [rbp[j] for j in s] for r, s in nova_sets.items()},
               "by_target": {}}
    for ti, t in enumerate(targets):
        att, IG = attributions(ti)
        rt = {}
        # man_sys_z (Fig. 5i display): z-score across systems of the system-row manuscript contribution
        Ssys = rbp_level(GL[:, ti, 145:160] * X_all[145:160][None])  # [models, 15, 356]
        Sz = (Ssys - Ssys.mean(1, keepdims=True)) / (Ssys.std(1, keepdims=True) + 1e-12)
        rbp_att = {m: rbp_level(a) for m, a in att.items()}
        rbp_att["man_sys_z"] = Sz[:, systems.index("neuron")]
        for meth, U in rbp_att.items():
            ens = U.mean(0)
            r = {}
            for nm_, j in (("NOVA1", iN1), ("NOVA2", iN2)):
                rk = np.array([rank_desc(U[m], j) for m in range(nm)]); rka = np.array([rank_desc(np.abs(U[m]), j) for m in range(nm)])
                r[nm_] = {"rank_signed_ensemble": rank_desc(ens, j), "rank_abs_ensemble": rank_desc(np.abs(ens), j),
                          "rank_signed_fold0_ensemble": rank_desc(U[f0].mean(0), j), "rank_signed_chr2_seen_ensemble": rank_desc(U[seen].mean(0), j),
                          "rank_signed_per_model_median": float(np.median(rk)), "rank_signed_per_model_iqr": [float(np.percentile(rk, 25)), float(np.percentile(rk, 75))],
                          "rank_signed_per_model_min_max": [int(rk.min()), int(rk.max())],
                          "frac_models_top10_signed": float((rk <= 10).mean()), "frac_models_top36_signed": float((rk <= 36).mean()),
                          "rank_abs_per_model_median": float(np.median(rka)), "frac_models_top10_abs": float((rka <= 10).mean()),
                          "ensemble_value": float(ens[j]), "frac_models_positive": float((U[:, j] > 0).mean()),
                          "per_model_rank_signed": rk.tolist()}
            top = np.argsort(-ens)[:10]; topa = np.argsort(-np.abs(ens))[:10]
            single_top = np.argsort(-U, 1)[:, :10]; single_topa = np.argsort(-np.abs(U), 1)[:, :10]
            r["top10_signed_ensemble"] = [{"rbp": rbp[j], "value": float(ens[j]), "frac_single_model_top10": float(np.mean([j in s for s in single_top])),
                                           "frac_same_sign": float((np.sign(U[:, j]) == np.sign(ens[j])).mean())} for j in top]
            r["top10_abs_ensemble"] = [{"rbp": rbp[j], "value": float(ens[j]), "frac_single_model_top10_abs": float(np.mean([j in s for s in single_topa])),
                                        "frac_same_sign": float((np.sign(U[:, j]) == np.sign(ens[j])).mean())} for j in topa]
            ss = (np.sign(U) == np.sign(ens)[None]).mean(0)
            r["sign_consistency_median_over_rbps"] = float(np.median(ss))
            r["frac_rbps_same_sign_ge90pct_models"] = float((ss >= 0.9).mean())
            r["spearman_abs_attribution_vs_abs_neuron_system_z"] = float(spearmanr(np.abs(ens), np.abs(xs_neu))[0])
            r["stability_rbp"] = stability(U, f0, h1, h2, seen, rbp, rng)
            if meth != "man_sys_z":
                r["sum_over_rbps_mean"] = float(U.sum(1).mean())
                pd.DataFrame({"rbp": rbp, "ensemble35": ens, "fold0_20": U[f0].mean(0), "chr2_seen_15": U[seen].mean(0),
                              "fold0_seeds1_10": U[h1].mean(0), "fold0_seeds11_20": U[h2].mean(0), "frac_models_same_sign": ss,
                              "neuron_system_z": xs_neu}).sort_values("ensemble35").to_csv(OUT / f"ensemble_rbp_{t}_{meth}.tsv", sep="\t", index=False, float_format="%.6g")
            rt[meth] = r
        # sign / contribution mode score (system entry gradient; input = neuron system z)
        gs_sys = GL[:, ti, sn, :NR]  # [models, 356]
        gs_ct = GL[:, ti, neu, :NR]  # [models, 10, 356]
        def mode(g):
            return ((g > 0) & (xs_neu > 0)).mean(axis=tuple(range(g.ndim - 1))) - ((g < 0) & (xs_neu < 0)).mean(axis=tuple(range(g.ndim - 1)))
        ms_sys, ms_ct = mode(gs_sys), mode(gs_ct)
        gsc = (np.sign(gs_sys) == np.sign(gs_sys.mean(0))[None]).mean(0)
        half_mode = float(spearmanr(mode(gs_sys[h1]), mode(gs_sys[h2]))[0])
        rt["sign"] = {"mode_score_system_row": {"NOVA1": float(ms_sys[iN1]), "NOVA2": float(ms_sys[iN2]),
                                                "nova1_rank_desc": rank_desc(ms_sys, iN1), "n_rbps_mode_ge_0.9": int((ms_sys >= 0.9).sum()),
                                                "n_rbps_mode_le_-0.9": int((ms_sys <= -0.9).sum()),
                                                "top10": [(rbp[j], float(ms_sys[j])) for j in np.argsort(-ms_sys)[:10]],
                                                "bottom10": [(rbp[j], float(ms_sys[j])) for j in np.argsort(ms_sys)[:10]],
                                                "half_ensemble_spearman_fold0": half_mode},
                      "mode_score_neuron_cell_types": {"NOVA1": float(ms_ct[iN1]), "NOVA2": float(ms_ct[iN2]), "nova1_rank_desc": rank_desc(ms_ct, iN1),
                                                       "half_ensemble_spearman_fold0": float(spearmanr(mode(gs_ct[h1]), mode(gs_ct[h2]))[0])},
                      "gradient_sign_consistency_system_row": {"NOVA1": float(gsc[iN1]), "NOVA2": float(gsc[iN2]),
                                                               "median_over_rbps": float(np.median(gsc)), "frac_rbps_ge_0.9": float((gsc >= 0.9).mean()),
                                                               "nova1_frac_models_positive": float((gs_sys[:, iN1] > 0).mean())}}
        # higher levels for the additive methods
        lv = {}
        for meth in ("man_ct", "man_sys", "ig_ct", "ig_sys"):
            U = rbp_level(att[meth]); levels = {}
            levels["rbp"] = stability(U, f0, h1, h2, seen, rbp, rng)
            for k in KS:
                M = np.zeros((nm, k))
                for c in range(k):
                    M[:, c] = U[:, modules[k] == c].sum(1)
                names = [f"module{k}_{c}(" + ",".join(rbp[j] for j in np.nonzero(modules[k] == c)[0][:6]) + ("..." if (modules[k] == c).sum() > 6 else "") + f";n={(modules[k] == c).sum()})" for c in range(k)]
                st = stability(M, f0, h1, h2, seen, names, rng)
                cN = modules[k][iN1]
                st["nova1_module"] = {"value_ensemble": float(M[:, cN].mean(0)), "rank_signed": rank_desc(M.mean(0), cN), "rank_abs": rank_desc(np.abs(M.mean(0)), cN),
                                      "frac_same_sign": float((np.sign(M[:, cN]) == np.sign(M[:, cN].mean())).mean())}
                levels[f"modules_{k}"] = st
            for r_, s_ in nova_sets.items():
                v = U[:, s_].sum(1)
                rand = np.array([U[:, rng.choice(NR, len(s_), replace=False)].sum(1).mean() for _ in range(2000)])
                levels[f"nova1_set_r{r_}"] = {"size": int(len(s_)), "ensemble_value": float(v.mean()), "frac_same_sign": float((np.sign(v) == np.sign(v.mean())).mean()),
                                              "fold0_value": float(v[f0].mean()), "chr2_seen_value": float(v[seen].mean()),
                                              "abs_percentile_vs_random_sets": float((np.abs(rand) < abs(v.mean())).mean()),
                                              "half_fold0": [float(v[h1].mean()), float(v[h2].mean())]}
            B = np.stack([att[meth][:, :NR].sum(1), att[meth][:, NR:].sum(1)], 1)
            levels["blocks"] = {"system_block": {"ensemble": float(B[:, 0].mean()), "frac_same_sign": float((np.sign(B[:, 0]) == np.sign(B[:, 0].mean())).mean())},
                                "cell_type_block": {"ensemble": float(B[:, 1].mean()), "frac_same_sign": float((np.sign(B[:, 1]) == np.sign(B[:, 1].mean())).mean())},
                                "half_fold0": [B[h1].mean(0).tolist(), B[h2].mean(0).tolist()]}
            # principal directions
            if meth == "man_ct":
                P = pc_level(X_all[neu][None], GL[:, ti, neu]).mean(1)
            elif meth == "man_sys":
                P = pc_level(X_all[sn][None], GL[:, ti, sn])
            elif meth == "ig_ct":
                Pc = pc_level((X_all - base)[None], GP[:, ti])
                P = Pc[:, neu].mean(1) - Pc[:, trn].mean(1)
            else:
                P = pc_level((X_all[sn] - base)[None], GP[:, ti, sn])
            st = stability(P[:, :NPC], f0, h1, h2, seen, pc_names[:NPC], rng)
            st["values_ensemble"] = {n: float(x) for n, x in zip(pc_names, P.mean(0))}
            st["frac_same_sign"] = {n: float((np.sign(P[:, i]) == np.sign(P[:, i].mean())).mean()) for i, n in enumerate(pc_names)}
            st["sum_check_vs_rbp_total"] = float(np.abs(P.sum(1) - U.sum(1)).max())
            for kk in (1, 3, 5, 10):
                st[f"top{kk}_share_of_total"] = float(P[:, :kk].sum(1).mean() / (P.sum(1).mean() + 1e-300))
            levels["principal_directions"] = st
            tot = U.sum(1)
            levels["total"] = {"ensemble": float(tot.mean()), "frac_same_sign": float((np.sign(tot) == np.sign(tot.mean())).mean()),
                               "fold0": float(tot[f0].mean()), "chr2_seen": float(tot[seen].mean()), "sd_over_models": float(tot.std())}
            lv[meth] = levels
        results["by_target"][t] = {"methods": rt, "levels": lv}
    (OUT / "attrib.json").write_text(json.dumps(results, indent=1))

    # ---------- compact print ----------
    print("== step 3: size of the targets (35 models) ==")
    for t, s in size.items():
        if t.startswith("observed"):
            print(t, json.dumps(s)); continue
        dd = s["neuron_minus_other_training"]
        print(f"{t:12s} tissue-indep {s['tissue_independent_part']['mean']:+.4f} | neuron-minus-other {dd['mean']:+.5f} (sd {dd['sd']:.5f}, frac<0 {dd['frac_negative']:.2f}; "
              f"fold0 {s['neuron_minus_other_training_fold0']['mean']:+.5f} frac<0 {s['neuron_minus_other_training_fold0']['frac_negative']:.2f}; "
              f"seen {s['neuron_minus_other_training_chr2_seen']['mean']:+.5f} frac<0 {s['neuron_minus_other_training_chr2_seen']['frac_negative']:.2f}) "
              f"| ratio to indep {s['abs_neuron_minus_other_over_abs_tissue_independent']:.3f} | sd over cts {s['sd_over_training_cell_types']['mean']:.4f} "
              f"| system row neuron-minus-other {s['system_row_neuron_minus_other_systems']['mean']:+.5f} frac<0 {s['system_row_neuron_minus_other_systems']['frac_negative']:.2f}")
    print("== step 4: RBP-level ==")
    for t in targets:
        for meth, r in results["by_target"][t]["methods"].items():
            if meth == "sign":
                ms = r["mode_score_system_row"]; gc = r["gradient_sign_consistency_system_row"]
                print(f"{t:12s} sign      mode(sys) NOVA1 {ms['NOVA1']:+.2f} NOVA2 {ms['NOVA2']:+.2f} rank {ms['nova1_rank_desc']} half-sp {ms['half_ensemble_spearman_fold0']:.2f} | "
                      f"grad sign consistency NOVA1 {gc['NOVA1']:.2f} median {gc['median_over_rbps']:.2f} frac>=0.9 {gc['frac_rbps_ge_0.9']:.2f}")
                continue
            n1, n2, st = r["NOVA1"], r["NOVA2"], r["stability_rbp"]
            print(f"{t:12s} {meth:9s} NOVA1 ens {n1['rank_signed_ensemble']:3d} (abs {n1['rank_abs_ensemble']:3d}) f0 {n1['rank_signed_fold0_ensemble']:3d} seen {n1['rank_signed_chr2_seen_ensemble']:3d} "
                  f"model med {n1['rank_signed_per_model_median']:5.0f} top10 {n1['frac_models_top10_signed']:.2f} | NOVA2 ens {n2['rank_signed_ensemble']:3d} | "
                  f"half-sp {st.get('spearman_half_fold0', float('nan')):.3f} f0-vs-seen {st.get('spearman_fold0_vs_chr2_seen', float('nan')):.3f} pair {st.get('spearman_single_model_pairs_median', float('nan')):.3f} "
                  f"| top10 {[x['rbp'] for x in r['top10_signed_ensemble'][:5]]} | |att|~|z| {r['spearman_abs_attribution_vs_abs_neuron_system_z']:.2f}")
    print("== step 5: levels ==")
    for t in targets:
        for meth, levels in results["by_target"][t]["levels"].items():
            row = []
            for name, st in levels.items():
                if name.startswith("nova1_set") or name == "blocks":
                    continue
                if name == "total":
                    row.append(f"total {st['ensemble']:+.4f} sign {st['frac_same_sign']:.2f}"); continue
                row.append(f"{name}: sp {st.get('spearman_half_fold0', float('nan')):.2f} top {st['top_unit'][:18]} {st['top_unit_ensemble_value']:+.4f} sign {st['top_unit_same_sign_all']:.2f}{' R' if st['reproducible'] else ''}")
            print(f"{t:12s} {meth:7s} | " + " | ".join(row))


if __name__ == "__main__":
    main()
