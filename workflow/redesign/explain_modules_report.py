#!/usr/bin/env python3
"""Reproducibility of gradient attributions at the level of single RBPs, co-expression modules and principal
directions. Analysis stage, reading the outputs of explain_modules.py from R2/explain/modules/.

Cell-type groups: the 15 developmental systems, plus two lineage groups inside systems (training cell types only):
skeletal muscle (somite myotome-1/2, migrating hypaxial muscle-2, head mesoderm head muscle) and cardiomyocyte
(splanchnic LPM atria cardiomyocyte-2, cardiomyocyte-1, sinoatrial node).
Levels: rbp (356), mod5/10/20/40/80 (module sums), pcrot5/10/20/40 (rotated-basis integrated gradients on the first k
principal directions), pcproj5/10/20 (RBP attribution projected on the first k loadings).
Group-level statistics, per group, level and aggregate (signed = mean attribution x sign of the observed centred
deviation; absolute = mean |attribution|):
  half       Spearman between the averages over fold-0 seeds 1-10 and 11-20
  pair       mean Spearman over the 190 pairs of single fold-0 models
  triple     mean Spearman of 3-model averages within fold 0 (seeds 1-3 vs 4-6, 7-9 vs 10-12, 13-15 vs 16-18)
  Cross-fold comparisons (different held-out sites and training sites). Runs with the same seed start from the same
  weights and move little in 1-2 epochs (weight correlation ~0.99 across folds), so folds 1-4 (seeds 1-3) are compared
  with fold-0 models of other seeds ("indep") and, for contrast, with the same seeds ("same_init"):
  xfold_triple_indep      fold f 3-model average vs fold-0 triples 4-6 ... 16-18, mean
  xfold_triple_same_init  fold f 3-model average vs fold-0 seeds 1-3 average, mean
  xfold_pooled_indep      folds 1-4 12-model average vs fold-0 seeds 4-20 average
  xfold_single_indep / _same_init   single models
  Untrained models (rebuilt from the seeds): trained_vs_untrained_same_seed, untrained_pair, and for the signed aggregate
  the change made by training (trained minus untrained): learned_half, learned_pair, learned_xfold_triple_indep
  other      mean Spearman between the seeds 1-10 average of this system and the seeds 11-20 average of each other
             system (how much of the agreement is shared by all systems)
  input      (absolute only) Spearman between the fold-0 average and the input magnitude of the unit in the group
             (|RBP z|, |sum of member z| for modules, |v_k . z| for principal directions)
  half_partial_input, xfold_pooled_indep_partial_input, untrained_half_partial_input   (absolute only) the same after
             removing the rank of the input magnitude from both sides
Per-site statistics (fold 0, 1,000 random sites, attribution averaged over the system's training cell types): per
site Pearson and Spearman over units between single models (mean over pairs) and between half-ensembles; the same
with the second model's vector taken from a different site of the same system (shared-input null); trained versus
untrained model of the same seed; and the change made by training (trained minus untrained) between single models and
between half-ensembles; all sites and the quarter of sites with the largest ensemble |predicted system deviation|.
Also written: known_regulators.tsv, modules.tsv, principal_directions.tsv, top_input_rbps_sign.tsv (sign consistency of
the 25 RBPs with the largest input displacement per group, trained vs untrained), report.json (neuron top-10 RBPs).
Run order: explain_modules.py, explain_modules.py --init, explain_modules_report.py (explain_modules_map2.py and
explain_modules_initpred.py are independent of this one).
Usage: python explain_modules_report.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import R2  # noqa: E402

D = R2 / "explain/modules"
CUTS = [5, 10, 20, 40, 80]
MAP2 = "ENSG00000078018"
LINEAGES = {"skeletal muscle": ["somite_myotome-1", "somite_myotome-2", "somite_migrating hypaxial muscle-2", "head mesoderm_head muscle"],
            "cardiomyocyte": ["splanchnic LPM_atria cardiomyocyte-2", "splanchnic LPM_cardiomyocyte-1", "splanchnic LPM_sinoatrial node (SAN)"]}
KNOWN = {"neuron": {"down": ["PTBP1"], "up": ["PTBP2", "SRRM4", "SRRM3", "ELAVL2", "ELAVL3", "ELAVL4", "NOVA1", "NOVA2", "RBFOX1", "RBFOX2", "RBFOX3", "CELF4", "KHDRBS3"]},
         "sensory neuron": {"down": ["PTBP1"], "up": ["PTBP2", "SRRM4", "SRRM3", "ELAVL2", "ELAVL3", "ELAVL4", "NOVA1", "NOVA2", "RBFOX1", "RBFOX3", "CELF4"]},
         "epidermis": {"up": ["ESRP1", "ESRP2"], "down": []},
         "skeletal muscle": {"up": ["MBNL1", "MBNL2", "RBM24", "RBFOX1", "RBM20", "CELF2"], "down": ["CELF1", "PTBP1"]},
         "cardiomyocyte": {"up": ["MBNL1", "MBNL2", "RBM20", "RBM24", "RBFOX1", "CELF2"], "down": ["CELF1", "PTBP1"]}}


def sp(a, b):
    return float(spearmanr(a, b)[0])


def rowcorr(X, Y):
    """Pearson correlation along the last axis."""
    X = X - X.mean(-1, keepdims=True); Y = Y - Y.mean(-1, keepdims=True)
    return (X * Y).sum(-1) / np.sqrt((X ** 2).sum(-1) * (Y ** 2).sum(-1) + 1e-30)


def main():
    u = np.load(D / "units.npz", allow_pickle=True)
    names = list(u["rbp_names"]); n = len(names); groups_u = json.loads(str(u["groups"])); V = u["V"]; frac = u["var_frac"]
    labels = {K: u[f"labels{K}"] for K in CUTS}
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); train = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    Z = e["z"][:len(ct)].astype(np.float64)  # RBP-level input difference of each cell type = its z (mean over training types 0)
    systems = sorted(set(ct.system.values))
    grp = {s: (ct.system.values == s) & train for s in systems}
    for g, members in LINEAGES.items():
        m = ct.cell_type.isin(members).values & train; assert m.sum() == len(members), g; grp[g] = m

    lev = {"rbp": np.arange(n)}
    for K in CUTS:
        a, b = groups_u[f"mod{K}"]; lev[f"mod{K}"] = np.arange(a, b)
    a, b = groups_u["pcrot"]
    for k in (5, 10, 20, 40):
        lev[f"pcrot{k}"] = np.arange(a, a + k)
    a, b = groups_u["pcproj"]
    for k in (5, 10, 20):
        lev[f"pcproj{k}"] = np.arange(a, a + k)
    # input magnitude per unit and cell type
    Mk = {K: np.eye(K)[labels[K]] for K in CUTS}
    def input_mag(level, Zc):
        if level == "rbp":
            return np.abs(Zc)
        if level.startswith("mod"):
            return np.abs(Zc @ Mk[int(level[3:])])
        k = int(level[5:]) if level.startswith("pcrot") else int(level[6:])
        return np.abs(Zc @ V[:, :k])

    agg = {f: np.load(D / f"agg_fold{f}.npz", allow_pickle=True) for f in range(5)}
    agi = {f: np.load(D / f"agg_fold{f}_init.npz", allow_pickle=True) for f in range(5)}
    def group_agg(src, f, g, kind):
        a = src[f]; m = grp[g]; cnt = a["n_cov_ct"][m].sum()
        return a[f"{kind}_sum"][:, m].sum(1) / cnt  # [models, units]
    G = {(f, g, k): group_agg(agg, f, g, k) for f in range(5) for g in grp for k in ("signed", "absolute")}
    GI = {(f, g, k): group_agg(agi, f, g, k) for f in range(5) for g in grp for k in ("signed", "absolute")}
    TRI = (0, 3, 6, 9, 12, 15)  # fold-0 seed triples 1-3, 4-6, ..., 16-18; folds 1-4 have seeds 1-3 (same initial weights as 1-3)

    rows = []
    for g in grp:
        for kind in ("signed", "absolute"):
            A0 = G[(0, g, kind)]
            for L, idx in lev.items():
                X = A0[:, idx]; h1, h2 = X[:10].mean(0), X[10:].mean(0)
                FX = {f: G[(f, g, kind)][:, idx] for f in (1, 2, 3, 4)}
                r = dict(group=g, aggregate=kind, level=L, units=len(idx), pairs_cov=int(agg[0]["n_cov_ct"][grp[g]].sum()))
                r["half"] = sp(h1, h2); r["half_pearson"] = float(np.corrcoef(h1, h2)[0, 1])
                r["pair"] = float(np.mean([sp(X[i], X[j]) for i, j in combinations(range(20), 2)]))
                r["triple"] = float(np.mean([sp(X[a_:a_ + 3].mean(0), X[a_ + 3:a_ + 6].mean(0)) for a_ in (0, 6, 12)]))
                # cross-fold (different held-out sites, different training sites): independent = different seeds
                r["xfold_triple_indep"] = float(np.mean([sp(FX[f].mean(0), X[t:t + 3].mean(0)) for f in FX for t in TRI[1:]]))
                r["xfold_triple_same_init"] = float(np.mean([sp(FX[f].mean(0), X[0:3].mean(0)) for f in FX]))
                r["xfold_pooled_indep"] = sp(X[3:].mean(0), np.mean([FX[f].mean(0) for f in FX], 0))
                r["xfold_single_indep"] = float(np.mean([sp(FX[f][a_], X[b_]) for f in FX for a_ in range(3) for b_ in range(3, 20)]))
                r["xfold_single_same_init"] = float(np.mean([sp(FX[f][a_], X[a_]) for f in FX for a_ in range(3)]))
                # untrained models rebuilt from the same seeds
                I0 = GI[(0, g, kind)][:, idx]
                r["trained_vs_untrained_same_seed"] = float(np.mean([sp(X[i], I0[i]) for i in range(20)]))
                r["untrained_pair"] = float(np.mean([sp(I0[i], I0[j]) for i, j in combinations(range(20), 2)]))
                if kind == "signed":  # what training added (signed aggregates are linear in the attributions)
                    Lc = X - I0; FL = {f: FX[f] - GI[(f, g, kind)][:, idx] for f in FX}
                    r["learned_half"] = sp(Lc[:10].mean(0), Lc[10:].mean(0))
                    r["learned_pair"] = float(np.mean([sp(Lc[i], Lc[j]) for i, j in combinations(range(20), 2)]))
                    r["learned_xfold_triple_indep"] = float(np.mean([sp(FL[f].mean(0), Lc[t:t + 3].mean(0)) for f in FL for t in TRI[1:]]))
                if g in systems:
                    r["other"] = float(np.mean([sp(h1, G[(0, g2, kind)][10:, idx].mean(0)) for g2 in systems if g2 != g]))
                if kind == "absolute":
                    w = agg[0]["n_cov_ct"][grp[g]]
                    im = (input_mag(L, Z[grp[g]]) * w[:, None]).sum(0) / w.sum()
                    r["input"] = sp(X.mean(0), im)
                    # agreement beyond the input magnitude: Spearman of rank residuals after regressing on the input rank
                    def resid(v):
                        rv, ri = rankdata(v), rankdata(im)
                        return rv - np.polyval(np.polyfit(ri, rv, 1), ri)
                    r["half_partial_input"] = sp(resid(h1), resid(h2))
                    r["xfold_pooled_indep_partial_input"] = sp(resid(X[3:].mean(0)), resid(np.mean([FX[f].mean(0) for f in FX], 0)))
                    r["untrained_half_partial_input"] = sp(resid(I0[:10].mean(0)), resid(I0[10:].mean(0)))
                rows.append(r)
    stab = pd.DataFrame(rows)
    stab.to_csv(D / "stability_group_level.tsv", sep="\t", index=False, float_format="%.3f")

    # per-site stability
    ps = np.load(D / "persite_fold0.npz", allow_pickle=True)
    psi = np.load(D / "persite_fold0_init.npz", allow_pickle=True)
    assert (ps["sites"] == psi["sites"]).all()
    A = ps["A"].astype(np.float32)  # [20, sites, systems, units]
    AI = psi["A"].astype(np.float32)
    is_map2 = ps["genes"] == MAP2
    Ar, AIr = A[:, ~is_map2], AI[:, ~is_map2]
    rng = np.random.default_rng(1)
    nS = Ar.shape[1]
    perm = rng.permutation(nS)
    while (perm == np.arange(nS)).any():
        perm = rng.permutation(nS)
    prow = []
    pairs = list(combinations(range(20), 2))

    def unit_norm(Y):
        Ys = Y - Y.mean(-1, keepdims=True)
        return Ys / (np.sqrt((Ys ** 2).sum(-1, keepdims=True)) + 1e-30)

    for si, s in enumerate(systems):
        tot = Ar[:, :, si, lev["rbp"]].sum(-1).mean(0)  # ensemble predicted system-mean centred deviation per site
        top = np.abs(tot) >= np.quantile(np.abs(tot), 0.75)
        for L, idx in lev.items():
            X = Ar[:, :, si][..., idx].astype(np.float64)  # [20, sites, U]
            XI = AIr[:, :, si][..., idx].astype(np.float64)
            for meth in ("pearson", "spearman"):
                tr = (lambda Y: rankdata(Y, axis=-1)) if meth == "spearman" else (lambda Y: Y)
                Ys, YIs = unit_norm(tr(X)), unit_norm(tr(XI)); YLs = unit_norm(tr(X - XI))
                pc = np.mean([(Ys[a_] * Ys[b_]).sum(-1) for a_, b_ in pairs], 0)  # [sites]
                pn = np.mean([(Ys[a_] * Ys[b_][perm]).sum(-1) for a_, b_ in pairs], 0)
                ti = np.mean([(Ys[a_] * YIs[a_]).sum(-1) for a_ in range(20)], 0)
                lp = np.mean([(YLs[a_] * YLs[b_]).sum(-1) for a_, b_ in pairs], 0)
                h1, h2 = unit_norm(tr(X[:10].mean(0))), unit_norm(tr(X[10:].mean(0)))
                hc = (h1 * h2).sum(-1); hn = (h1 * h2[perm]).sum(-1)
                l1, l2 = unit_norm(tr((X - XI)[:10].mean(0))), unit_norm(tr((X - XI)[10:].mean(0)))
                lh = (l1 * l2).sum(-1); lhn = (l1 * l2[perm]).sum(-1)
                for sub, msk in (("all", np.ones(nS, bool)), ("top_quarter", top)):
                    prow.append(dict(system=s, level=L, method=meth, sites=sub, n=int(msk.sum()),
                                     pair_same_site=float(np.median(pc[msk])), pair_other_site=float(np.median(pn[msk])),
                                     half_same_site=float(np.median(hc[msk])), half_other_site=float(np.median(hn[msk])),
                                     trained_vs_untrained_same_seed=float(np.median(ti[msk])),
                                     learned_pair=float(np.median(lp[msk])), learned_half=float(np.median(lh[msk])),
                                     learned_half_other_site=float(np.median(lhn[msk]))))
    persite = pd.DataFrame(prow)
    persite.to_csv(D / "stability_per_site.tsv", sep="\t", index=False, float_format="%.3f")

    # neuron top 10 RBPs and NOVA1, system level
    rank_of = lambda v: (len(v) - rankdata(v, method="ordinal") + 1).astype(int)  # noqa: E731  1 = largest
    top_rows = {}
    for g in ("neuron", "sensory neuron", "neural progenitor"):
        top_rows[g] = {}
        for kind in ("signed", "absolute"):
            X = G[(0, g, kind)][:, :n]
            full = X.mean(0); rk_seed = np.array([rank_of(x) for x in X])
            r1, r2 = rank_of(X[:10].mean(0)), rank_of(X[10:].mean(0))
            folds = [rank_of(G[(f, g, kind)][:, :n].mean(0)) for f in (1, 2, 3, 4)]
            pooled = rank_of(np.mean([G[(f, g, kind)][:, :n].mean(0) for f in (1, 2, 3, 4)], 0))
            r417 = rank_of(X[3:].mean(0))
            zg = Z[grp[g]].mean(0)
            order = list(np.argsort(-full)[:10])
            nova = names.index("NOVA1")
            lst = []
            for i in order + ([nova] if nova not in order else []):
                lst.append(dict(rbp=names[i], value=float(full[i]), rank_full=int(rank_of(full)[i]), rank_half1=int(r1[i]), rank_half2=int(r2[i]),
                                rank_seed_median=float(np.median(rk_seed[:, i])), rank_seed_iqr=[float(np.quantile(rk_seed[:, i], .25)), float(np.quantile(rk_seed[:, i], .75))],
                                seeds_in_top10=int((rk_seed[:, i] <= 10).sum()), seeds_in_top36=int((rk_seed[:, i] <= 36).sum()),
                                rank_folds1_4=[int(fr[i]) for fr in folds], rank_folds1_4_pooled=int(pooled[i]), rank_fold0_seeds4_20=int(r417[i]), mean_z=float(zg[i]),
                                module10=int(labels[10][i]), module20=int(labels[20][i])))
            top_rows[g][kind] = lst

    # known regulators per group
    krows = []
    for g, d in KNOWN.items():
        for kind in ("signed", "absolute"):
            X = G[(0, g, kind)][:, :n]; full = X.mean(0); rf = rank_of(full)
            r1, r2 = rank_of(X[:10].mean(0)), rank_of(X[10:].mean(0))
            pooled = rank_of(np.mean([G[(f, g, kind)][:, :n].mean(0) for f in (1, 2, 3, 4)], 0))
            r417 = rank_of(X[3:].mean(0))
            zg = Z[grp[g]].mean(0)
            for direction, genes in d.items():
                for gene in genes:
                    if gene not in names:
                        continue
                    i = names.index(gene)
                    krows.append(dict(group=g, aggregate=kind, rbp=gene, expected=direction, mean_z=float(zg[i]), value=float(full[i]),
                                      rank_full=int(rf[i]), rank_half1=int(r1[i]), rank_half2=int(r2[i]), rank_fold0_seeds4_20=int(r417[i]), rank_folds1_4_pooled=int(pooled[i]),
                                      seeds_positive=int((X[:, i] > 0).sum()),
                                      module10=int(labels[10][i]), module20=int(labels[20][i]), module40=int(labels[40][i])))
    known = pd.DataFrame(krows)
    known.to_csv(D / "known_regulators.tsv", sep="\t", index=False, float_format="%.4g")

    # RBPs with the largest input displacement in a group: is their signed attribution consistent in sign across
    # trained seeds and independent folds, compared with untrained models (where the sign is random)?
    trows = []
    for g in ("neuron", "sensory neuron", "neural progenitor", "epidermis", "skeletal muscle", "cardiomyocyte"):
        X = G[(0, g, "signed")][:, :n]; XU = GI[(0, g, "signed")][:, :n]
        XF = np.concatenate([G[(f, g, "signed")][:, :n] for f in (1, 2, 3, 4)])
        tot = float((agg[0]["d_signed_sum"][:, grp[g]].sum(1) / agg[0]["n_cov_ct"][grp[g]].sum()).mean())
        zg = Z[grp[g]].mean(0); rf = rank_of(X.mean(0))
        for i in np.argsort(-np.abs(zg))[:25]:
            trows.append(dict(group=g, rbp=names[i], mean_z=float(zg[i]), share_of_signed_total=float(X[:, i].mean() / tot), rank_full=int(rf[i]),
                              seeds_positive=int((X[:, i] > 0).sum()), fold_models_positive=int((XF[:, i] > 0).sum()),
                              untrained_seeds_positive=int((XU[:, i] > 0).sum())))
    pd.DataFrame(trows).to_csv(D / "top_input_rbps_sign.tsv", sep="\t", index=False, float_format="%.4g")

    # modules: membership, mean z per group, attribution per group (signed/absolute) with seed and fold agreement
    mrows = []
    for K in CUTS:
        a0 = groups_u[f"mod{K}"][0]
        for k in range(K):
            mem = [names[i] for i in np.nonzero(labels[K] == k)[0]]
            r = dict(cut=K, module=k, size=len(mem))
            for g in grp:
                zg = Z[grp[g]].mean(0)[labels[K] == k]
                r[f"{g}|mean_z"] = float(zg.mean())
                for kind in ("signed", "absolute"):
                    X = G[(0, g, kind)][:, a0 + k]
                    r[f"{g}|{kind}"] = float(X.mean())
                    if kind == "signed":
                        r[f"{g}|signed_seeds_same_sign"] = int((np.sign(X) == np.sign(X.mean())).sum())
                        r[f"{g}|signed_folds_same_sign_as_fold0_seeds4_20"] = int(sum(np.sign(G[(f, g, kind)][:, a0 + k].mean()) == np.sign(X[3:].mean()) for f in (1, 2, 3, 4)))
            r["members"] = ",".join(mem)
            mrows.append(r)
    mods = pd.DataFrame(mrows)
    mods.to_csv(D / "modules.tsv", sep="\t", index=False, float_format="%.4g")

    # principal directions: variance share, top loadings, mean score per system
    prow2 = []
    for k in range(10):
        v = V[:, k]; o = np.argsort(v)
        r = dict(pc=k + 1, var_frac=float(frac[k]), top_positive=",".join(names[i] for i in o[::-1][:12]), top_negative=",".join(names[i] for i in o[:12]))
        for g in grp:
            r[f"{g}|score"] = float((Z[grp[g]] @ v).mean())
        prow2.append(r)
    pcs = pd.DataFrame(prow2)
    pcs.to_csv(D / "principal_directions.tsv", sep="\t", index=False, float_format="%.3f")

    # MAP2 natural sites in the per-site arrays (fold-0 held-out, neuron system mean)
    m2 = {}
    if is_map2.any():
        Am = A[:, is_map2]
        ni = systems.index("neuron")
        for j in range(Am.shape[1]):
            key = f"{ps['type'][is_map2][j]}_{int(ps['pos'][is_map2][j])}"
            d = {"neuron_predicted_centred_deviation_ensemble": float(Am[:, j, ni, lev['rbp']].sum(-1).mean()),
                 "covered_training_cell_types": int(ps["n_cov_ct"][is_map2][j].sum())}
            for L in ("rbp", "mod10", "mod20", "mod40", "pcrot5", "pcrot10", "pcrot20"):
                X = Am[:, j, ni][:, lev[L]].astype(np.float64)
                d[L] = {"half_spearman": sp(X[:10].mean(0), X[10:].mean(0)),
                        "pair_spearman": float(np.mean([sp(X[a_], X[b_]) for a_, b_ in pairs]))}
            Xr = Am[:, j, ni][:, :n].astype(np.float64)
            d["nova1_rank_full"] = int(rank_of(Xr.mean(0))[names.index("NOVA1")])
            m2[key] = d

    out = dict(levels={L: int(len(i)) for L, i in lev.items()},
               pc_var_frac_first10=[float(x) for x in frac[:10]],
               group_pairs={g: int(agg[0]["n_cov_ct"][grp[g]].sum()) for g in grp},
               top_rbps=top_rows, map2_sites_neuron=m2)
    (D / "report.json").write_text(json.dumps(out, indent=1))
    # console summary
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for kind in ("signed", "absolute"):
        print(f"\n== group-level stability, {kind} ==")
        cols = ["half", "pair", "triple", "xfold3", "xfold", "other"] + (["input"] if kind == "absolute" else [])
        t = stab[stab["aggregate"] == kind].pivot(index="group", columns="level", values="half")
        print("half-ensemble Spearman:\n", t[list(lev)].round(2).to_string())
        t = stab[stab["aggregate"] == kind].pivot(index="group", columns="level", values="xfold_pooled_indep")
        print("cross-fold Spearman (fold 0 seeds 4-20 vs folds 1-4 seeds 1-3):\n", t[list(lev)].round(2).to_string())


if __name__ == "__main__":
    main()
