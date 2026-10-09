#!/usr/bin/env python3
"""External test of RBP-specific explanations: the FiLM model's in-silico knockdown versus measured splicing changes
after shRNA (and CRISPR) knockdown of RBPs in HepG2 and K562 (ENCODE, Van Nostrand et al. 2020).

Observed (explain_encode_events.py): per experiment, skipped-exon events whose cassette acceptor and donor both match
our sites; dPSI = knockdown PSI minus control PSI (rMATS sample 1 is the knockdown; checked in experiments.tsv by the
target's own junction reads). Significant events: rMATS FDR < 0.05, P < 0.05, |dPSI| > 0.05, >= 20 junction reads in each
sample (summed over replicates).

Model: FiLM deviation part, D(i, c) = [h_i, 1] . g(x_c). The in-silico knockdown of RBP r in cell type c lowers r's
cell-type z-score by delta (the cell-type-minus-system entry of the condition vector, system entry unchanged; variant
"system": lower the system entry instead, which lowers the cell type's z-score by the same amount and also its system
context) and recomputes D exactly: dD(i) = [h_i, 1] . (g(x_c') - g(x_c)). The mean is held fixed (a knockdown in one
cell type does not move the reference), so dD is the predicted change of logit usage at site i. Exon effect = mean of dD at
the cassette acceptor and donor. delta = 2 SD by default; "measured": the knockdown size at the mRNA level from the
target's junction-read fraction ratio rho (knockdown / control), converted to the z scale of the matched cell type:
delta = -(ln(1 + rho * CPM) - ln(1 + CPM)) / SD over training cell types of ln(1 + CPM).
Matched cell types: HepG2 -> endoderm_hepatocyte-1 (held out) and -2; K562 -> blood_erythroid (held out) and
blood_megakaryocyte; the prediction is the mean over the two. Unrelated cell types (neuron_V1, limb_forelimb) as a
cell-type control. Models never trained on the event's chromosome: sites on a cross-validation fold's chromosomes ->
that fold's three seeds; test and validation chromosomes -> the three final models; predictions averaged over seeds.

Tests per experiment (>= 20 significant mapped events): Spearman and Pearson correlation of predicted exon effect versus
observed dPSI; specificity null: the same correlation for the in-silico knockdown of each of the other 355 RBPs
(percentile of the true RBP); module: knock down every RBP whose expression correlates >= 0.8 with the target across
training cell types (null: the modules of the other RBPs). Data-only references: correlation with the mean dPSI of the
same event over the other knockdowns in the same cell line (generic knockdown response) and with the same RBP's knockdown
in the other cell line.

Output (R2/explain/encode_kd/): per_experiment.tsv, summary.json.
Usage: python -I explain_encode_kd.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, FOLDS, R2, EPS  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, g_values  # noqa: E402

OUT = R2 / "explain/encode_kd"
MATCH = {"HepG2": ["endoderm_hepatocyte-1", "endoderm_hepatocyte-2"], "K562": ["blood_erythroid", "blood_megakaryocyte"]}
OFF = ["neuron_V1", "limb_forelimb"]
SEEDS = (1, 2, 3)
MIN_SIG, MIN_READS, MODULE_R = 20, 20, 0.8


def run_path(fold, seed):
    return R2 / "runs" / (f"film_embed_fold{fold}_seed{seed}_v2.pt" if fold >= 0 else f"film_embed_fold-1_seed{seed}_final2.pt")


def fold_of(chrom):
    for f, cs in FOLDS.items():
        if chrom in cs:
            return f
    return -1


def col_corr(y, P):
    """Pearson correlation of vector y [n] with each column of P [n, k]."""
    yc = y - y.mean(); Pc = P - P.mean(0)
    den = np.sqrt((yc ** 2).sum() * (Pc ** 2).sum(0))
    return np.where(den > 0, yc @ Pc / np.where(den > 0, den, 1), np.nan)


def col_spearman(y, P):
    return col_corr(rankdata(y), np.apply_along_axis(rankdata, 0, P))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--delta", type=float, default=2.0)
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    nct = len(ct); train_ct = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    rbp = list(e["rbp_names"]); nr = len(rbp); ri = {r: i for i, r in enumerate(rbp)}
    lc_tr = e["log_cpm"][:nct][train_ct].astype(np.float64); sd_r = lc_tr.std(0); sd_r[sd_r == 0] = 1
    cpm = np.expm1(e["log_cpm"][:nct].astype(np.float64))
    C = np.corrcoef(lc_tr.T); modules = [np.nonzero(C[r] >= MODULE_R)[0] for r in range(nr)]

    E = pd.read_csv(OUT / "events_se.tsv.gz", sep="\t")
    o = np.load(OUT / "obs_se.npz", allow_pickle=True); O = pd.DataFrame({k: o[k] for k in o.files})
    X = pd.read_csv(OUT / "experiments.tsv", sep="\t")
    O["dpsi"] = O.psi1 - O.psi2  # sample 1 = knockdown
    O["ok_reads"] = (O.ijc1 + O.sjc1 >= MIN_READS) & (O.ijc2 + O.sjc2 >= MIN_READS)
    O["sig"] = (O.fdr < 0.05) & (O.pval < 0.05) & (O.dpsi.abs() > 0.05) & O.ok_reads & O.dpsi.notna()

    # dPSI matrix over all mapped events x experiments (for the data-only references)
    ev_ids = np.unique(O.event.values); ev_pos = {v: i for i, v in enumerate(ev_ids)}
    Dm = np.full((len(ev_ids), len(X)), np.nan, np.float32)
    okr = O[O.ok_reads & O.dpsi.notna()]
    Dm[[ev_pos[v] for v in okr.event.values], okr.file_index.values] = okr.dpsi.values

    sig_events = np.unique(O.event[O.sig].values)
    Es = E.set_index("event").loc[sig_events]
    acc, don = Es.cas_acc_site.values.astype(int), Es.cas_don_site.values.astype(int)
    need = np.unique(np.concatenate([acc, don])); loc = {s: i for i, s in enumerate(need)}
    site_fold = np.array([fold_of(c) for c in sites.chrom.values[need]])
    pooled = (R[need] * train_ct).sum(1) / np.maximum((N[need] * train_ct).sum(1), 1)
    covered = ((N[need] >= 30) & train_ct).sum(1) >= 2
    site_alt = covered & (pooled >= EPS) & (pooled <= 1 - EPS)
    ev_alt = site_alt[[loc[s] for s in acc]] & site_alt[[loc[s] for s in don]]
    ev_index = {v: i for i, v in enumerate(sig_events)}
    print(f"significant mapped SE events (any experiment): {len(sig_events)}, sites {len(need)}; "
          f"both sites alternative in embryo data: {ev_alt.mean():.3f}", flush=True)

    # condition configurations
    cts = MATCH["HepG2"] + MATCH["K562"] + OFF; cidx = {c: list(ct.cell_type).index(c) for c in cts}
    cfg_X, cfg_c, keys = [], [], {}
    def add(key, c, x):
        keys[key] = len(cfg_X); cfg_X.append(x); cfg_c.append(cidx[c])
    for c in cts:
        x0 = X_cond[cidx[c]].astype(np.float64)
        for r in range(nr):
            for mode, cols in (("ct", [nr + r]), ("sys", [r]), ("ct_module", list(nr + modules[r])), ("sys_module", list(modules[r]))):
                x = x0.copy(); x[cols] -= args.delta; add((mode, c, r), c, x)
    X["kd_ratio"] = np.clip(X.target_frac_ratio_s1_over_s2.values, 0.02, 1.0)
    for k, row in X.iterrows():
        r = ri[row.target]
        for c in MATCH[row.cell]:
            x = X_cond[cidx[c]].astype(np.float64).copy(); cp = cpm[cidx[c], r]
            d = -(np.log1p(row.kd_ratio * cp) - np.log1p(cp)) / sd_r[r] if np.isfinite(row.kd_ratio) else 0.0
            x[nr + r] -= d; add(("measured", c, k), c, x)
    cfg_X = np.array(cfg_X, np.float32); cfg_c = np.array(cfg_c)
    print(f"{len(cfg_X)} condition configurations", flush=True)

    # exon effect per (event, configuration), averaged over seeds; models never trained on the event's chromosome
    ev_fold = site_fold[[loc[s] for s in acc]]
    assert (ev_fold == site_fold[[loc[s] for s in don]]).all()
    P = np.zeros((len(sig_events), len(cfg_X)), np.float32)
    Fs_cache = {}
    for f in sorted(set(ev_fold)):
        rows = np.nonzero(ev_fold == f)[0]
        Fs = standardized_features(F, sites, f)
        for seed in SEEDS:
            m = load_film(run_path(f, seed), 384, X_cond.shape[1], nct, n_sys, sys_idx, dev)
            Ha = site_h(m, Fs, acc[rows], dev); Hd = site_h(m, Fs, don[rows], dev)
            G0 = g_values(m, X_cond, dev); Gk = g_values(m, cfg_X, dev)
            dG = Gk - G0[cfg_c]
            P[rows] += (((Ha + Hd) / 2) @ dG.T / len(SEEDS)).astype(np.float32)
        print(f"  fold {f}: {len(rows)} events", flush=True)
    del Fs

    def kcols(mode, cells, r_list):
        return np.array([[keys[(mode, c, r)] for r in r_list] for c in cells])  # [cells, len(r_list)]

    rec = []
    all_r = np.arange(nr)
    for k, row in X.iterrows():
        sub = O[(O.file_index == k) & O.sig]
        sub = sub[sub.event.isin(ev_index)]
        if row.target not in ri:
            continue
        r = ri[row.target]; res = dict(file_index=k, accession=row.accession, target=row.target, cell=row.cell, assay=row.assay,
                                       experiment=row.experiment, kd_ratio=float(row.target_frac_ratio_s1_over_s2), n_sig=len(sub))
        if len(sub) < MIN_SIG:
            rec.append(res); continue
        ei = np.array([ev_index[v] for v in sub.event.values]); y = sub.dpsi.values.astype(np.float64)
        alt_frac = float(ev_alt[ei].mean())
        cells = MATCH[row.cell]
        def stats(mode, cells_, prefix):
            K = kcols(mode, cells_, all_r)
            Pm = P[ei][:, K].mean(1) if K.shape[0] > 1 else P[ei][:, K[0]]  # [n, nr]
            sp = col_spearman(y, Pm); pe = col_corr(y, Pm)
            others = np.delete(sp, r)
            res[f"{prefix}_spearman"] = float(sp[r]); res[f"{prefix}_pearson"] = float(pe[r])
            res[f"{prefix}_percentile"] = float((others < sp[r]).mean())
            res[f"{prefix}_others_mean"] = float(np.nanmean(others)); res[f"{prefix}_others_sd"] = float(np.nanstd(others))
            res[f"{prefix}_sign_agree"] = float((np.sign(Pm[:, r]) == np.sign(y)).mean())
            return Pm
        Pm = stats("ct", cells, "ct")
        stats("sys", cells, "sys")
        Pmod = stats("ct_module", cells, "module")
        res["module_size"] = int(len(modules[r]))
        for c in cells:
            stats("ct", [c], f"ct_{c.split('_', 1)[1].replace(' ', '')}")
        stats("ct", OFF, "offtype")
        # measured knockdown size
        Km = np.array([keys[("measured", c, k)] for c in cells])
        pm = P[ei][:, Km].mean(1)
        if np.isfinite(row.kd_ratio):
            res["measured_spearman"] = float(col_spearman(y, pm[:, None])[0]); res["measured_delta_z"] = float(
                np.mean([-(np.log1p(row.kd_ratio * cpm[cidx[c], r]) - np.log1p(cpm[cidx[c], r])) / sd_r[r] for c in cells]))
        # usage scale (control PSI as the baseline)
        p0 = np.clip(sub.psi2.values, EPS, 1 - EPS); lg = np.log(p0 / (1 - p0))
        pu = 1 / (1 + np.exp(-(lg + Pm[:, r]))) - p0
        res["ct_usage_pearson"] = float(np.corrcoef(y, pu)[0, 1])
        # observed logit change
        p1 = np.clip(sub.psi1.values, EPS, 1 - EPS); yl = np.log(p1 / (1 - p1)) - lg
        res["ct_logit_pearson"] = float(col_corr(yl, Pm[:, r:r + 1])[0])
        # embryo-alternative events only
        a = ev_alt[ei]; res["alt_frac"] = alt_frac; res["n_sig_alt"] = int(a.sum())
        if a.sum() >= MIN_SIG:
            sp = col_spearman(y[a], Pm[a]); res["alt_ct_spearman"] = float(sp[r]); res["alt_ct_percentile"] = float((np.delete(sp, r) < sp[r]).mean())
        # collinearity of the 356 in-silico knockdowns over these events
        Cc = np.corrcoef(Pm.T); iu = np.triu_indices(nr, 1)
        res["pred_mean_abs_pairwise_corr"] = float(np.nanmean(np.abs(Cc[iu])))
        sv = np.linalg.svd(Pm - Pm.mean(0), compute_uv=False) ** 2
        res["pred_participation_ratio"] = float(sv.sum() ** 2 / (sv ** 2).sum())
        res["pred_abs_mean_matched"] = float(np.abs(Pm[:, r]).mean())
        # data-only references
        rows_d = np.array([ev_pos[v] for v in sub.event.values])
        same_line = (X.cell.values == row.cell) & (X.target.values != row.target)
        gen = np.nanmean(Dm[rows_d][:, same_line], 1); ok = ~np.isnan(gen)
        res["generic_spearman"] = float(col_spearman(y[ok], gen[ok][:, None])[0]) if ok.sum() >= MIN_SIG else None
        other_line = (X.cell.values != row.cell) & (X.target.values == row.target)
        if other_line.any():
            ol = np.nanmean(Dm[rows_d][:, other_line], 1); ok = ~np.isnan(ol)
            res["other_line_same_rbp_spearman"] = float(col_spearman(y[ok], ol[ok][:, None])[0]) if ok.sum() >= MIN_SIG else None
            res["other_line_n"] = int(ok.sum())
        rec.append(res)
    T = pd.DataFrame(rec); T.to_csv(OUT / "per_experiment.tsv", sep="\t", index=False)

    def agg(df, col, pct=None):
        v = df[col].dropna().values
        out = dict(n=int(len(v)), mean=float(v.mean()) if len(v) else None, median=float(np.median(v)) if len(v) else None,
                   frac_positive=float((v > 0).mean()) if len(v) else None)
        if len(v) >= 6:
            out["wilcoxon_p_vs0"] = float(wilcoxon(v).pvalue)
        if pct and pct in df:
            p = df[pct].dropna().values
            out.update(percentile_mean=float(p.mean()), percentile_wilcoxon_p_vs_half=float(wilcoxon(p - 0.5).pvalue),
                       frac_top10pct=float((p >= 0.9).mean()), frac_bottom10pct=float((p <= 0.1).mean()))
        return out
    summ = {"settings": dict(delta_z=args.delta, min_sig_events=MIN_SIG, min_reads=MIN_READS, module_r=MODULE_R,
                             matched_cell_types=MATCH, unrelated_cell_types=OFF, seeds=SEEDS,
                             significance="FDR<0.05, P<0.05, |dPSI|>0.05")}
    for name, df in (("shRNA", T[(T.assay == "shRNA RNA-seq") & (T.n_sig >= MIN_SIG)]),
                     ("CRISPR", T[(T.assay == "CRISPR RNA-seq") & (T.n_sig >= MIN_SIG)]),
                     ("all", T[T.n_sig >= MIN_SIG])):
        s = {"experiments": int(len(df)), "rbps": int(df.target.nunique()) if len(df) else 0,
             "median_sig_events": float(df.n_sig.median()) if len(df) else None}
        if len(df) == 0:
            summ[name] = s; continue
        for col, pct in (("ct_spearman", "ct_percentile"), ("ct_pearson", None), ("sys_spearman", "sys_percentile"),
                         ("module_spearman", "module_percentile"), ("offtype_spearman", "offtype_percentile"),
                         ("measured_spearman", None), ("ct_usage_pearson", None), ("ct_logit_pearson", None),
                         ("alt_ct_spearman", "alt_ct_percentile"), ("ct_others_mean", None), ("generic_spearman", None),
                         ("other_line_same_rbp_spearman", None), ("pred_mean_abs_pairwise_corr", None),
                         ("pred_participation_ratio", None), ("ct_sign_agree", None)):
            if col in df:
                s[col] = agg(df, col, pct)
        d = (df.ct_spearman - df.ct_others_mean).dropna().values
        s["ct_minus_others_mean"] = dict(mean=float(d.mean()), wilcoxon_p=float(wilcoxon(d).pvalue) if len(d) >= 6 else None)
        summ[name] = s
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
