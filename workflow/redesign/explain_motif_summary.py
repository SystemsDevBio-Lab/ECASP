#!/usr/bin/env python3
"""Summary of the motif-grounding tests (explain_motif_data.py, explain_motif_model.py, explain_motif_map2.py), plus the
data-level stability check: the per-site correlations recomputed from two random halves of the cells
(round2/diag/half_counts.npz; a cell type counts in a half when it has >= 75 spanning reads there), so data-level
findings can be asked the same question as the model's half-ensembles: do both halves agree?

Verdict per literature motif, RBP and RNA-map position:
  data agrees   raw correlation shift in the expected direction (p < 0.05), same direction after removing the top 10
                principal components of the other RBPs' expression (p < 0.05), composition-matched control z >= 2 in
                the expected direction, and both cell halves in the expected direction (p < 0.05 each)
  model agrees  ensemble gradient shift in the expected direction (p < 0.05), both half-ensembles p < 0.05 in that
                direction, >= 15 of 20 seeds in that direction, composition-matched control z >= 2
Outputs (R2/explain/motif/): summary.json, rnamap_verdicts.tsv, data_half_diag.tsv
Usage: python explain_motif_summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_motif_common import (OUT, R2, COMBOS, REGION_NAMES, CANONICAL, base_data, site_sets, masked_corr, motif_groups,  # noqa: E402
                                  shift_stats, canonical_tests, save_json, MIN_EVAL)
from round2_train import logit_u  # noqa: E402


def main():
    b = base_data(); sets = site_sets(b); idx = sets["data"]; sites = b["sites"]; types = sites.type.values[idx]
    tr = np.nonzero(b["train_ct"])[0]; zt = b["z"][b["train_ct"]]; mrbps = b["mrbps"]; mi = b["midx"]; names = b["names"]
    hz = np.load(R2 / "diag/half_counts.npz")
    full_cov = b["N"][idx][:, tr] >= MIN_EVAL
    dens = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[idx]).astype(np.float32)
    groups = motif_groups(dens, types)
    seq = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx])
    half_t, half_can = [], []
    for h in (0, 1):
        R = hz["R"][:, h, :][:, idx].T[:, tr]; N = hz["N"][:, h, :][:, idx].T[:, tr]
        W = full_cov & (N >= 75); L = logit_u(R, N)
        with np.errstate(all="ignore"):
            Y = np.where(W, L - np.nanmean(np.where(W, L, np.nan), 1, keepdims=True), 0.0)
        keep = W.sum(1) >= 5
        C = masked_corr(Y, W, zt); C[~keep] = 0.0  # sites with < 5 usable cell types in this half contribute 0
        print(f"half {h}: sites with >= 5 cell types at >= 75 reads: {keep.sum()} of {len(idx)}", flush=True)
        g_keep = {k: (hi & keep[:, None], lo & keep[:, None]) for k, (hi, lo) in groups.items()}
        half_t.append({k: np.diag(shift_stats(np.nan_to_num(C[:, mi]), *g_keep[k])[1]) for k in COMBOS})
        half_can.append(canonical_tests(np.nan_to_num(C[keep]), seq[keep], types[keep], names, {}))
    rows = []
    for t, k in COMBOS:
        for j, g in enumerate(mrbps):
            rows.append(dict(rbp=g, type=t, region=REGION_NAMES[k], t_half1=half_t[0][(t, k)][j], t_half2=half_t[1][(t, k)][j]))
    hd = pd.DataFrame(rows); hd.to_csv(OUT / "data_half_diag.tsv", sep="\t", index=False)
    ok = hd.t_half1.notna() & hd.t_half2.notna()
    half_corr = float(np.corrcoef(hd.t_half1[ok], hd.t_half2[ok])[0, 1])
    print(f"data-level diagonal t, cell half 1 vs half 2: correlation {half_corr:.3f} over {ok.sum()} RBP x region entries", flush=True)

    # data-level passing combinations with half-split and model values
    dc = pd.read_csv(OUT / "data_candidates.tsv", sep="\t"); mc = pd.read_csv(OUT / "model_candidates.tsv", sep="\t")
    dp = dc[dc.passes_all].merge(hd, on=["rbp", "type", "region"]).merge(
        mc[["rbp", "type", "region", "t", "t_h1", "t_h2", "seeds_same_sign", "motif_percentile", "shuffle_z"]].rename(
            columns={"t": "model_t", "t_h1": "model_t_h1", "t_h2": "model_t_h2", "seeds_same_sign": "model_seeds_same_sign",
                     "motif_percentile": "model_motif_percentile", "shuffle_z": "model_shuffle_z"}), on=["rbp", "type", "region"])
    dp["both_cell_halves_p05_same_sign"] = (np.abs(dp.t_half1) > 1.96) & (np.abs(dp.t_half2) > 1.96) & (np.sign(dp.t_half1) == np.sign(dp.t)) & (np.sign(dp.t_half2) == np.sign(dp.t))
    dp["model_same_direction_stable"] = (np.sign(dp.model_t) == np.sign(dp.t)) & (np.abs(dp.model_t_h1) > 1.96) & (np.abs(dp.model_t_h2) > 1.96) & \
        (np.sign(dp.model_t_h1) == np.sign(dp.t)) & (np.sign(dp.model_t_h2) == np.sign(dp.t))
    print(dp[["rbp", "type", "region", "role", "t", "t_res", "motif_percentile", "shuffle_z", "t_half1", "t_half2", "both_cell_halves_p05_same_sign",
              "model_t", "model_t_h1", "model_t_h2", "model_seeds_same_sign", "model_shuffle_z"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)

    # RNA-map verdicts
    d = pd.read_csv(OUT / "data_canonical.tsv", sep="\t"); m = pd.read_csv(OUT / "model_canonical.tsv", sep="\t")
    key = ["motif", "rbp", "type", "region"]
    hc = half_can[0][key + ["t"]].rename(columns={"t": "data_t_half1"}).merge(half_can[1][key + ["t"]].rename(columns={"t": "data_t_half2"}), on=key)
    v = d[(d.analysis == "raw") & (d.expected != 0)][key + ["role", "expected", "expected_for_this_rbp", "tentative", "t", "p", "rank_among_356_rbps", "control_z"]].rename(
        columns={"t": "data_t", "p": "data_p", "rank_among_356_rbps": "data_rank", "control_z": "data_control_z"})
    v = v.merge(d[d.analysis == "residual_10pc"][key + ["t", "p"]].rename(columns={"t": "data_res_t", "p": "data_res_p"}), on=key).merge(hc, on=key)
    me = m[m.analysis == "gradient_ensemble"][key + ["t", "p", "rank_among_356_rbps", "control_z", "seeds_positive", "seeds_negative"]].rename(
        columns={"t": "model_t", "p": "model_p", "rank_among_356_rbps": "model_rank", "control_z": "model_control_z"})
    v = v.merge(me, on=key).merge(m[m.analysis == "gradient_half1"][key + ["t"]].rename(columns={"t": "model_t_h1"}), on=key).merge(
        m[m.analysis == "gradient_half2"][key + ["t"]].rename(columns={"t": "model_t_h2"}), on=key).merge(
        m[m.analysis == "gradient_neuron_ensemble"][key + ["t"]].rename(columns={"t": "model_neuron_t"}), on=key)
    e = v.expected
    v["data_expected_direction"] = (np.sign(v.data_t) == e) & (v.data_p < 0.05)
    v["data_agrees"] = v.data_expected_direction & (np.sign(v.data_res_t) == e) & (v.data_res_p < 0.05) & (e * v.data_control_z >= 2) & \
        (e * v.data_t_half1 > 1.96) & (e * v.data_t_half2 > 1.96)
    v["model_seeds_expected"] = np.where(e > 0, v.seeds_positive, v.seeds_negative)
    v["model_expected_direction"] = (np.sign(v.model_t) == e) & (v.model_p < 0.05)
    v["model_agrees"] = v.model_expected_direction & (e * v.model_t_h1 > 1.96) & (e * v.model_t_h2 > 1.96) & (v.model_seeds_expected >= 15) & (e * v.model_control_z >= 2)
    v["model_opposite_stable"] = (np.sign(v.model_t) == -e) & (v.model_p < 0.05) & (-e * v.model_t_h1 > 1.96) & (-e * v.model_t_h2 > 1.96)
    v.to_csv(OUT / "rnamap_verdicts.tsv", sep="\t", index=False)
    vv = v[v.expected_for_this_rbp]
    print("\nRNA-map verdicts (expected positions only):")
    print(vv[["rbp", "type", "region", "expected", "data_t", "data_res_t", "data_t_half1", "data_t_half2", "data_control_z", "data_agrees",
              "model_t", "model_t_h1", "model_t_h2", "model_seeds_expected", "model_control_z", "model_agrees", "model_opposite_stable"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2g}"), flush=True)
    # positional contrast: donor downstream intron (regions 3, 4) minus acceptor upstream intron (regions 0, 1); RNA map predicts > 0
    pc = []
    for (mo, r), grp in v[v.expected_for_this_rbp].groupby(["motif", "rbp"]):
        dn = grp[(grp.type == "donor") & grp.region.isin(["+21..+100", "+101..+400"])]; up = grp[(grp.type == "acceptor") & grp.region.isin(["-400..-101", "-100..-21"])]
        if len(dn) and len(up):
            pc.append(dict(motif=mo, rbp=r, data_contrast=float(dn.data_t.mean() - up.data_t.mean()), data_res_contrast=float(dn.data_res_t.mean() - up.data_res_t.mean()),
                           model_contrast=float(dn.model_t.mean() - up.model_t.mean()),
                           model_half1_contrast=float(dn.model_t_h1.mean() - up.model_t_h1.mean()), model_half2_contrast=float(dn.model_t_h2.mean() - up.model_t_h2.mean())))
    pc = pd.DataFrame(pc)
    print("\npositional contrast (mean t downstream-intron donors minus upstream-intron acceptors; RNA map predicts > 0):")
    print(pc.to_string(index=False, float_format=lambda x: f"{x:.2g}"))

    dj = json.load(open(OUT / "data_level.json")); mj = json.load(open(OUT / "model_level.json")); m2 = json.load(open(OUT / "map2.json"))
    summary = dict(
        data_level=dict(n_sites=dj["n_sites"], specificity_joint={k: dj["specificity"][k]["joint_over_combinations"] for k in dj["specificity"]},
                        criteria_null=dj["criteria_null"], passing=dp.to_dict("records"), cell_half_correlation_of_diagonal_t=half_corr),
        model_level=dict(n_sites=mj["n_sites"], specificity_joint={k: v_["joint"] for k, v_ in mj["specificity"].items()}, criteria_null=mj["criteria_null"],
                         criteria_counts=mj["criteria_counts"], passing=mj["passing"], diag_half_corr=mj["diag_half_corr"],
                         gradient_site_agreement_half=mj["gradient_site_agreement_half"], gradient_site_agreement_seed_pairs=mj["gradient_site_agreement_seed_pairs"],
                         model_vs_data=mj["model_vs_data"]),
        rnamap=dict(n_expected_entries=int(len(vv)), data_expected_direction=int(vv.data_expected_direction.sum()), data_agrees=int(vv.data_agrees.sum()),
                    model_expected_direction=int(vv.model_expected_direction.sum()), model_agrees=int(vv.model_agrees.sum()),
                    model_opposite_stable=int(vv.model_opposite_stable.sum()),
                    data_agrees_rows=vv[vv.data_agrees][key].to_dict("records"), model_agrees_rows=vv[vv.model_agrees][key].to_dict("records"),
                    positional_contrast=pc.to_dict("records")),
        map2=dict(model_reference=m2["model_reference"], variant_effect=m2["variant_effect_cryptic_donor_neurons"], data=m2["data"],
                  knockout={k: {kk: vv_ for kk, vv_ in x.items() if kk != "strongest"} for k, x in m2["knockout"].items()},
                  motif=dict(ycay_percentile=m2["motif_content"]["YCAY_percentile_among_alternative_donors"]["canonical_ref"],
                             ycay_positions=m2["motif_content"]["YCAY_positions_relative_to_site"]["canonical_ref"],
                             nova1_pwm_percentile=m2["motif_content"]["NOVA1_PWM_percentile_among_alternative_donors"]["canonical_ref"]),
                  genome_context=m2["genome_context"]))
    save_json(summary, OUT / "summary.json")
    print("\nRNA-map counts:", {k: v_ for k, v_ in summary["rnamap"].items() if k in ("n_expected_entries", "data_expected_direction", "data_agrees", "model_expected_direction", "model_agrees", "model_opposite_stable")})


if __name__ == "__main__":
    main()
