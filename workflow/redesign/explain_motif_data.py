#!/usr/bin/env python3
"""Motif grounding, data level (no model).

Sites: alternative (pooled usage over training cell types within [0.02, 0.98]), training split, >= 150 spanning reads
in >= 10 training cell types. Per site: Pearson correlation over its covered training cell types between the observed
centred clipped-logit deviation and an RBP's cell-type expression (z); also with that expression after removing the
top principal components (10; 5 and 20 as sensitivity) of the other 355 RBPs' expression (collinearity control).
Motif test per (site type, region): sites with high density of RBP m's motif (top decile among sites of that type, or
hit present when most sites have none) versus sites with no hit, Welch t on the per-site correlation with RBP r's
expression, for all 127 x 127 (m, r). Diagonal specificity (double-centred matrix, non-family competitors, permutation
of motif labels), and the RNA-map check with literature motifs (explain_motif_common.CANONICAL).
Outputs (R2/explain/motif/): data_level.npz, data_diag.tsv, data_canonical.tsv, data_level.json
Usage: python explain_motif_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_motif_common import (OUT, R2, COMBOS, REGION_NAMES, REGION_ROLE, base_data, site_sets, observed_deviation,  # noqa: E402
                                  masked_corr, residualized_expression, motif_groups, family_mask, diag_tests,
                                  canonical_tests, shuffle_z, criteria, criteria_null, bh, save_json)


def diag_table(res, mrbps, label, shz=None):
    rows = []
    for t, k in COMBOS:
        r = res[(t, k)]
        for j, g in enumerate(mrbps):
            rows.append(dict(analysis=label, rbp=g, type=t, region=REGION_NAMES[k], role=REGION_ROLE[t][k], n_high=r["n_hi"][j],
                             n_low=r["n_no"][j], mean_shift=r["diag_d"][j], t=r["diag_t"][j], p=r["diag_p"][j],
                             motif_percentile=r["spec"]["motif_percentile"][j], expression_percentile=r["spec"]["expression_percentile"][j],
                             shuffle_z=shz[(t, k)][0][j, j] if shz else np.nan, shuffle_share=shz[(t, k)][1][j, j] if shz else np.nan,
                             shuffle_mean_t=shz[(t, k)][2][j, j] if shz else np.nan))
    df = pd.DataFrame(rows); df["fdr"] = bh(df.p.values)
    return df


def shuffled_for(idx):
    z = np.load(OUT / "shuffled_profiles.npz")
    pos = np.searchsorted(z["idx"], idx); assert np.array_equal(z["idx"][pos], idx)
    return z["dens"][pos]


def candidates(diag, a="raw", b="residual_10pc"):
    """(RBP, type, region) whose own-motif shift is significant (FDR < 0.05) both with raw and with residualized
    expression (same sign), specific (own motif within the top 5% of non-family motifs for that expression, raw), and
    beyond composition (|z| >= 2 against the shuffled PWMs, same sign, raw)."""
    A = diag[diag.analysis == a].set_index(["rbp", "type", "region"]); B = diag[diag.analysis == b].set_index(["rbp", "type", "region"])
    j = A.join(B[["t", "fdr", "motif_percentile", "shuffle_z"]], rsuffix="_res")
    j["sig_raw"] = j.fdr < 0.05; j["sig_res"] = (j.fdr_res < 0.05) & (np.sign(j.t_res) == np.sign(j.t))
    j["specific"] = j.motif_percentile <= 0.05
    j["beyond_composition"] = (np.abs(j.shuffle_z) >= 2) & (np.sign(j.shuffle_z) == np.sign(j.t))
    j["passes_all"] = j.sig_raw & j.sig_res & j.specific & j.beyond_composition
    return j.reset_index()


def summarize(res, label):
    out = {}
    for t, k in COMBOS:
        s = res[(t, k)]["spec"]
        out[f"{t} {REGION_NAMES[k]}"] = dict(mean_motif_percentile=s["mean_motif_percentile"], perm_p=s["perm_p"],
                                              null_mean=s["null_mean"], null_sd=s["null_sd"],
                                              mean_expression_percentile=s["mean_expression_percentile"], n_rbps=s["n_rbps"],
                                              n_diag_p05=int((res[(t, k)]["diag_p"] < 0.05).sum()))
    out["joint_over_combinations"] = {k: v for k, v in res["joint"].items() if k != "best_motif_percentile"}
    j = res["joint"]
    print(f"[{label}] joint best-percentile mean {j['mean_best']:.3f} (null {j['null_mean']:.3f}), p = {j['perm_p']:.4f}; "
          f"mean over combinations {j['mean_over_combinations']:.3f} (null {j['null_mean_over_combinations']:.3f}), p = {j['perm_p_mean_over_combinations']:.4f}")
    for key, v in out.items():
        if key != "joint_over_combinations":
            print(f"   {key:22s} mean motif percentile {v['mean_motif_percentile']:.3f} (null {v['null_mean']:.3f} +- {v['null_sd']:.3f}) "
                  f"p = {v['perm_p']:.4f}; expression percentile {v['mean_expression_percentile']:.3f}; diagonal p<0.05: {v['n_diag_p05']}/{v['n_rbps']}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = base_data(); sets = site_sets(b)
    idx = sets["data"]; sites = b["sites"]
    types = sites.type.values[idx]
    print(f"data-level sites: {len(idx)} (donors {(types == 'donor').sum()}, acceptors {(types == 'acceptor').sum()})", flush=True)
    Y, W = observed_deviation(b, idx)
    zt = b["z"][b["train_ct"]]; mi = b["midx"]; mrbps = b["mrbps"]
    C_all = masked_corr(Y, W, zt)                                  # [n, 356]
    res_all = residualized_expression(zt, range(zt.shape[1]), 10)  # [117, 356]
    C_res_all = masked_corr(Y, W, res_all)
    print(f"non-finite per-site correlations: raw {np.mean(~np.isfinite(C_all)):.5f}, residualized {np.mean(~np.isfinite(C_res_all)):.5f}", flush=True)
    dens = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[idx]).astype(np.float32)
    fam = family_mask(mrbps, dens)
    groups = motif_groups(dens, types)
    results, summ, tables, shzs = {}, {}, [], {}
    variants = {"raw": C_all[:, mi], "residual_10pc": C_res_all[:, mi]}
    for kk in (5, 20):
        variants[f"residual_{kk}pc"] = masked_corr(Y, W, residualized_expression(zt, mi, kk))
    dshuf = shuffled_for(idx)
    for name, V in variants.items():
        res = diag_tests(V, groups, fam, n_perm=10000 if name in ("raw", "residual_10pc") else 2000)
        results[name] = res; summ[name] = summarize(res, name)
        shz = shuffle_z(V, dshuf, types, {key: res[key]["t"] for key in COMBOS}) if name in ("raw", "residual_10pc") else None
        shzs[name] = shz
        tables.append(diag_table(res, mrbps, name, shz))
    diag = pd.concat(tables); diag.to_csv(OUT / "data_diag.tsv", sep="\t", index=False)
    cand = candidates(diag); cand.to_csv(OUT / "data_candidates.tsv", sep="\t", index=False)
    from scipy.stats import norm
    mats = {key: dict(t_raw=results["raw"][key]["t"], p_raw=2 * norm.sf(np.abs(results["raw"][key]["t"])), t_res=results["residual_10pc"][key]["t"],
                      p_res=2 * norm.sf(np.abs(results["residual_10pc"][key]["t"])), pm=results["raw"][key]["spec"]["pm"], shz=shzs["raw"][key][0])
            for key in COMBOS}
    cnull = criteria_null(mats, fam, 1000)
    print("criteria counts versus mismatched motif-expression pairs:", cnull)
    print("\ncounts over 127 RBPs x 10 (type, region):", {c: int(cand[c].sum()) for c in ("sig_raw", "sig_res", "specific", "beyond_composition", "passes_all")})
    print("RBP x region combinations passing all four data-level criteria:")
    print(cand[cand.passes_all][["rbp", "type", "region", "role", "n_high", "n_low", "t", "t_res", "motif_percentile", "shuffle_z", "fdr"]]
          .sort_values("fdr").to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    seq = np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx]
    cache = {}
    can = pd.concat([canonical_tests(C_all, seq, types, b["names"], cache).assign(analysis="raw"),
                     canonical_tests(C_res_all, seq, types, b["names"], cache).assign(analysis="residual_10pc")])
    can.to_csv(OUT / "data_canonical.tsv", sep="\t", index=False)
    np.savez_compressed(OUT / "data_level.npz", idx=idx, mrbps=np.array(mrbps), family=fam,
                        **{f"{n}_{t}_{k}_t": results[n][(t, k)]["t"] for n in ("raw", "residual_10pc") for t, k in COMBOS},
                        **{f"{n}_{t}_{k}_d": results[n][(t, k)]["d"] for n in ("raw", "residual_10pc") for t, k in COMBOS},
                        C_raw=C_all.astype(np.float32), C_res10=C_res_all.astype(np.float32))
    # the RNA-map expectations, compactly
    ex = can[(can.expected != 0)].copy()
    ex["agrees"] = (np.sign(ex.t) == ex.expected) & (ex.p < 0.05)
    ex["opposite"] = (np.sign(ex.t) == -ex.expected) & (ex.p < 0.05)
    print("\nRNA-map expectations (data):")
    print(ex[["analysis", "motif", "rbp", "type", "region", "role", "expected", "n_high", "n_low", "mean_shift", "t", "p", "rank_among_356_rbps", "control_z", "control_share_as_extreme"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    top = diag[(diag.analysis == "raw") & (diag.fdr < 0.05)].sort_values("p")
    print(f"\nraw diagonal shifts with FDR < 0.05: {len(top)} of {diag[diag.analysis == 'raw'].t.notna().sum()}")
    print(top.head(30).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    topr = diag[(diag.analysis == "residual_10pc") & (diag.fdr < 0.05)].sort_values("p")
    print(f"\nresidualized diagonal shifts with FDR < 0.05: {len(topr)}")
    print(topr.head(30).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    save_json(dict(n_sites=len(idx), n_donor=int((types == "donor").sum()), n_acceptor=int((types == "acceptor").sum()),
                   specificity=summ, criteria_counts={c: int(cand[c].sum()) for c in ("sig_raw", "sig_res", "specific", "beyond_composition", "passes_all")},
                   criteria_null=cnull,
                   passing=cand[cand.passes_all][["rbp", "type", "region", "t", "t_res", "motif_percentile", "shuffle_z"]].to_dict("records"), rna_map_counts={a: dict(tested=int((ex.analysis == a).sum()), agree=int(ex[ex.analysis == a].agrees.sum()),
                                                            opposite=int(ex[ex.analysis == a].opposite.sum())) for a in ("raw", "residual_10pc")}),
              OUT / "data_level.json")


if __name__ == "__main__":
    main()
