#!/usr/bin/env python3
"""Context for the ENCODE knockdown test (explain_encode_kd.py): is there RBP-specific signal in the measurements, does
the model capture cell-type differences between HepG2 and K562 at the same events, and does it predict the RBP-specific
part of each knockdown response.

1. Specificity in the data. For every RBP knocked down in both cell lines: over the events significant in line A,
   Spearman correlation of A's dPSI with the dPSI of the same RBP's knockdown in line B, and with every other knockdown
   in line B; percentile of the same RBP among them.
2. Positive control for the model at these events (no knockdown involved). Observed: control PSI in HepG2 minus control
   PSI in K562 (mean over the control samples of each line's experiments, >= 20 junction reads). Predicted: exon logit
   difference D(hepatocyte) - D(erythroid/megakaryocyte) (mean of the cassette acceptor and donor; models that never
   saw the event's chromosome; three seeds). Reference: the same difference observed in our embryo data (logit usage,
   >= 150 spanning reads in each of the four cell types' pools). Null: a mismatched pair (neuron vs limb).
3. RBP-specific part of each knockdown: dPSI minus its least-squares fit on the mean dPSI of the other knockdowns in the
   same line (generic response); Spearman with the in-silico knockdown of the true RBP and percentile among all 356.
4. Scale: median |predicted exon logit change| for a 2 SD in-silico knockdown versus median |observed logit change| at
   the significant events.

Output: R2/explain/encode_kd/specificity.json
Usage: python -I explain_encode_specificity.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2, EPS, MIN_EVAL  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, g_values  # noqa: E402
from explain_encode_kd import run_path, fold_of, col_spearman, MATCH, SEEDS, MIN_SIG, MIN_READS  # noqa: E402

OUT = R2 / "explain/encode_kd"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    nct = len(ct); train_ct = ~ct.held_out.values; ctl = list(ct.cell_type)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    E = pd.read_csv(OUT / "events_se.tsv.gz", sep="\t", usecols=["event", "cas_acc_site", "cas_don_site"]).set_index("event")
    o = np.load(OUT / "obs_se.npz", allow_pickle=True); O = pd.DataFrame({k: o[k] for k in o.files if k != "gene"})
    X = pd.read_csv(OUT / "experiments.tsv", sep="\t")
    O["dpsi"] = O.psi1 - O.psi2
    O["ok"] = (O.ijc1 + O.sjc1 >= MIN_READS) & (O.ijc2 + O.sjc2 >= MIN_READS) & O.dpsi.notna()
    O["sig"] = (O.fdr < 0.05) & (O.pval < 0.05) & (O.dpsi.abs() > 0.05) & O.ok
    ev = np.unique(O.event.values); evp = {v: i for i, v in enumerate(ev)}
    Dm = np.full((len(ev), len(X)), np.nan, np.float32); okr = O[O.ok]
    Dm[[evp[v] for v in okr.event.values], okr.file_index.values] = okr.dpsi.values
    res = {}

    # 1. specificity in the data
    rows = []
    for k, row in X.iterrows():
        sub = O[(O.file_index == k) & O.sig]
        if len(sub) < MIN_SIG:
            continue
        other = np.nonzero((X.cell.values != row.cell))[0]
        same = [j for j in other if X.target.values[j] == row.target]
        if not same:
            continue
        rr = np.array([evp[v] for v in sub.event.values]); y = sub.dpsi.values
        sp = []
        for j in other:
            x = Dm[rr, j]; m = ~np.isnan(x)
            sp.append(spearmanr(y[m], x[m])[0] if m.sum() >= MIN_SIG else np.nan)
        sp = np.array(sp); js = [list(other).index(j) for j in same]
        s_same = np.nanmean(sp[js]); others = np.delete(sp, js); others = others[~np.isnan(others)]
        rows.append(dict(target=row.target, cell=row.cell, same=float(s_same), others_mean=float(others.mean()),
                         percentile=float((others < s_same).mean())))
    T1 = pd.DataFrame(rows)
    res["data_specificity"] = dict(experiments=len(T1), same_rbp_other_line_mean=float(T1.same.mean()),
                                   other_rbps_other_line_mean=float(T1.others_mean.mean()),
                                   percentile_mean=float(T1.percentile.mean()), frac_top10pct=float((T1.percentile >= 0.9).mean()),
                                   frac_top1pct=float((T1.percentile >= 0.99).mean()),
                                   wilcoxon_p_percentile_vs_half=float(wilcoxon(T1.percentile.dropna() - 0.5).pvalue),
                                   experiments_with_percentile=int(T1.percentile.notna().sum()))

    # predictions: baseline D for 145 cell types and 2 SD in-silico knockdowns (cell-type entry) in the matched types
    acc_all = E.loc[ev, "cas_acc_site"].values.astype(int); don_all = E.loc[ev, "cas_don_site"].values.astype(int)
    efold = np.array([fold_of(c) for c in sites.chrom.values[acc_all]])
    cells = MATCH["HepG2"] + MATCH["K562"]; ci = [ctl.index(c) for c in cells]
    cfg = []
    for c in ci:
        for r in range(nr):
            x = X_cond[c].astype(np.float64).copy(); x[nr + r] -= 2.0; cfg.append(x)
    cfg = np.array(cfg, np.float32); cfg_c = np.repeat(ci, nr)
    D0 = np.zeros((len(ev), nct), np.float32); P = np.zeros((len(ev), len(cfg)), np.float32)
    for f in sorted(set(efold)):
        rr = np.nonzero(efold == f)[0]; Fs = standardized_features(F, sites, f)
        for seed in SEEDS:
            m = load_film(run_path(f, seed), 384, X_cond.shape[1], nct, n_sys, sys_idx, dev)
            Hb = (site_h(m, Fs, acc_all[rr], dev) + site_h(m, Fs, don_all[rr], dev)) / 2
            G0 = g_values(m, X_cond, dev)
            D0[rr] += (Hb @ G0.T / len(SEEDS)).astype(np.float32)
            P[rr] += (Hb @ (g_values(m, cfg, dev) - G0[cfg_c]).T / len(SEEDS)).astype(np.float32)
        del Fs

    # 2. positive control: HepG2 vs K562 control PSI
    pc = {}
    for line in ("HepG2", "K562"):
        cols = np.nonzero(X.cell.values == line)[0]
        Om = O[O.file_index.isin(cols) & (O.ijc2 + O.sjc2 >= MIN_READS) & O.psi2.notna()]
        pc[line] = Om.groupby("event").psi2.mean()
    both = pc["HepG2"].index.intersection(pc["K562"].index)
    d_line = (pc["HepG2"].loc[both] - pc["K562"].loc[both]).values
    bi = np.array([evp[v] for v in both])
    hep = [ctl.index(c) for c in MATCH["HepG2"]]; ery = [ctl.index(c) for c in MATCH["K562"]]
    pred = D0[bi][:, hep].mean(1) - D0[bi][:, ery].mean(1)
    mis = D0[bi][:, [ctl.index("neuron_V1")]].mean(1) - D0[bi][:, [ctl.index("limb_forelimb")]].mean(1)
    # embryo observation at both cassette sites
    def emb(site_idx, cts):
        Rs, Ns = R[site_idx][:, cts].sum(1), N[site_idx][:, cts].sum(1)
        p = np.clip(Rs / np.maximum(Ns, 1), EPS, 1 - EPS); return np.log(p / (1 - p)), Ns
    a_i, d_i = acc_all[bi], don_all[bi]
    la_h, na_h = emb(a_i, hep); la_e, na_e = emb(a_i, ery); ld_h, nd_h = emb(d_i, hep); ld_e, nd_e = emb(d_i, ery)
    emb_d = ((la_h - la_e) + (ld_h - ld_e)) / 2
    emb_ok = (np.minimum.reduce([na_h, na_e, nd_h, nd_e]) >= MIN_EVAL)
    big = np.abs(d_line) >= 0.1
    pooled_s = lambda i: (R[i] * train_ct).sum(1) / np.maximum((N[i] * train_ct).sum(1), 1)  # noqa: E731
    alt_e = emb_ok & (pooled_s(a_i) > EPS) & (pooled_s(a_i) < 1 - EPS) & (pooled_s(d_i) > EPS) & (pooled_s(d_i) < 1 - EPS)
    res["positive_control_line_difference"] = dict(
        events=int(len(both)),
        spearman_pred_all=float(spearmanr(pred, d_line)[0]), pearson_pred_all=float(pearsonr(pred, d_line)[0]),
        events_absdiff_ge_0_1=int(big.sum()), spearman_pred_absdiff_ge_0_1=float(spearmanr(pred[big], d_line[big])[0]),
        spearman_mismatched_pair_all=float(spearmanr(mis, d_line)[0]),
        spearman_mismatched_pair_absdiff_ge_0_1=float(spearmanr(mis[big], d_line[big])[0]),
        embryo_covered_events=int(emb_ok.sum()),
        spearman_embryo_observed_vs_line=float(spearmanr(emb_d[emb_ok], d_line[emb_ok])[0]),
        spearman_pred_on_embryo_covered=float(spearmanr(pred[emb_ok], d_line[emb_ok])[0]),
        spearman_pred_vs_embryo_observed=float(spearmanr(pred[emb_ok], emb_d[emb_ok])[0]),
        pearson_pred_vs_embryo_observed=float(pearsonr(pred[emb_ok], emb_d[emb_ok])[0]),
        embryo_alternative_events=int(alt_e.sum()),
        pearson_pred_vs_embryo_observed_alt=float(pearsonr(pred[alt_e], emb_d[alt_e])[0]),
        pearson_embryo_observed_vs_line_alt=float(pearsonr(emb_d[alt_e], d_line[alt_e])[0]),
        spearman_embryo_observed_vs_line_alt=float(spearmanr(emb_d[alt_e], d_line[alt_e])[0]),
        pearson_pred_vs_line_alt=float(pearsonr(pred[alt_e], d_line[alt_e])[0]),
        spearman_pred_vs_line_alt=float(spearmanr(pred[alt_e], d_line[alt_e])[0]))

    # 3. RBP-specific part of each knockdown, 4. scale
    rows = []; scale_pred, scale_obs = [], []
    for k, row in X.iterrows():
        if row.target not in rbp:
            continue
        sub = O[(O.file_index == k) & O.sig]
        if len(sub) < MIN_SIG:
            continue
        r = rbp.index(row.target); rr = np.array([evp[v] for v in sub.event.values]); y = sub.dpsi.values
        same_line = (X.cell.values == row.cell) & (X.target.values != row.target)
        gen = np.nanmean(Dm[rr][:, same_line], 1); m = ~np.isnan(gen)
        if m.sum() < MIN_SIG:
            continue
        A = np.c_[np.ones(m.sum()), gen[m]]; beta = np.linalg.lstsq(A, y[m], rcond=None)[0]; resid = y[m] - A @ beta
        cols = np.array([[ci.index(ctl.index(c)) * nr + q for q in range(nr)] for c in MATCH[row.cell]])
        Pm = P[rr[m]][:, cols].mean(1)
        sp = col_spearman(resid, Pm)
        rows.append(dict(target=row.target, cell=row.cell, assay=row.assay, n=int(m.sum()), resid_spearman=float(sp[r]),
                         resid_percentile=float((np.delete(sp, r) < sp[r]).mean()), generic_slope=float(beta[1])))
        p1 = np.clip(sub.psi1.values, EPS, 1 - EPS); p0 = np.clip(sub.psi2.values, EPS, 1 - EPS)
        scale_obs.append(np.median(np.abs(np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)))))
        scale_pred.append(np.median(np.abs(P[rr][:, cols].mean(1)[:, r])))
    T3 = pd.DataFrame(rows); T3.to_csv(OUT / "per_experiment_residual.tsv", sep="\t", index=False)
    sh = T3[T3.assay == "shRNA RNA-seq"]
    res["rbp_specific_part"] = dict(experiments=len(sh), resid_spearman_mean=float(sh.resid_spearman.mean()),
                                    resid_spearman_median=float(sh.resid_spearman.median()),
                                    wilcoxon_p_vs0=float(wilcoxon(sh.resid_spearman).pvalue),
                                    percentile_mean=float(sh.resid_percentile.mean()),
                                    wilcoxon_p_percentile_vs_half=float(wilcoxon(sh.resid_percentile - 0.5).pvalue),
                                    frac_top10pct=float((sh.resid_percentile >= 0.9).mean()),
                                    generic_slope_median=float(sh.generic_slope.median()))
    # baseline spread of the model's deviations at these events, for scale
    covt = train_ct
    res["scale"] = dict(median_abs_observed_logit_change_sig_events=float(np.median(scale_obs)),
                        median_abs_predicted_exon_logit_change_2sd=float(np.median(scale_pred)),
                        ratio=float(np.median(scale_obs) / np.median(scale_pred)),
                        median_abs_predicted_centred_deviation_matched_types=float(np.median(np.abs(
                            D0[:, hep + ery] - D0[:, covt].mean(1, keepdims=True)))))
    (OUT / "specificity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
