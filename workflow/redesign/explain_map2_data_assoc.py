#!/usr/bin/env python3
"""MAP2 variant chr2:209,696,351 G>T, model-independent ground truth, part 3: data-level association between MAP2
splicing and RBP expression, compared with the same association for all other genes.

A) Embryo training labels. For each alternative MAP2 site, over training cell types with >= 30 spanning reads:
   Spearman correlation between clipped logit usage and log CPM of each of the 356 RBPs and of each of the 14,564
   host genes in gene_expression.npz (non-RBP genes = those not among the RBP Ensembl IDs). Ranks of NOVA1/NOVA2 and
   other neural splicing regulators among RBPs, their percentile among non-RBP genes, top RBPs and genes, and how far
   the best RBP lies in the non-RBP distribution. Reliability of the cell-type usage profile: split-half correlation
   (two random halves of the cells, diag/half_counts.npz) and the fraction of the across-cell-type variance of usage
   that exceeds binomial sampling noise. Effective number of independent cell types: participation ratio of the
   cell-type correlation matrix of RBP expression, and the design effect of clustering within systems.
B) Embryo read level (BAM junction reads, read_classes.tsv from explain_map2_data_locus.py): long-exon inclusion is
   higher in neurons than neural progenitors; which RBPs differ most between the neuron and neural progenitor systems
   (log CPM), with NOVA1/NOVA2 positions; this single contrast cannot separate RBPs that co-vary with neuronal
   differentiation.
C) GTEx v8 adult tissues: long-exon inclusion (junctions into the exon vs. junctions skipping it, tissues with >= 50
   reads) against log1p median TPM of all genes (GTEx gene median TPM file): RBP ranks and non-RBP percentiles, across
   all tissues and within the 13 brain regions only.
Output: R2/explain/map2_data/assoc.json, assoc_rbp_embryo.tsv, assoc_rbp_gtex_all_tissues.tsv, assoc_rbp_gtex_brain_regions_only.tsv
Usage: python explain_map2_data_assoc.py
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, R2, EPS  # noqa: E402

OUT = R2 / "explain/map2_data"
GENE = "ENSG00000078018"
FOCUS = ["NOVA1", "NOVA2", "RBFOX1", "RBFOX2", "RBFOX3", "PTBP1", "PTBP2", "CELF1", "CELF2", "CELF4", "ELAVL2", "ELAVL3",
         "ELAVL4", "SRRM4", "MBNL1", "MBNL2", "QKI", "KHDRBS3"]
GTEX_TPM = R2.parent / "external/gtex_v8_download/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
MIN_N = 30


def rank_corr(y, X):
    """Spearman correlation of y [n] with every column of X [n, p]"""
    ry = stats.rankdata(y); RX = np.apply_along_axis(stats.rankdata, 0, X)
    ry = (ry - ry.mean()) / ry.std(); RX = (RX - RX.mean(0)) / np.where(RX.std(0) > 0, RX.std(0), np.inf)
    return (RX * ry[:, None]).mean(0)


def participation_ratio(M):
    """M [n units, p features]: effective dimension of the units' expression profiles. Each feature is standardized
    across units; the participation ratio (sum of eigenvalues)^2 / sum of squared eigenvalues of the unit-by-unit
    covariance (same non-zero spectrum as the feature covariance) counts how many independent axes of variation the
    units span, i.e. the effective number of independent units for a correlation across them."""
    sd = M.std(0); M = M[:, sd > 0]
    Z = (M - M.mean(0)) / M.std(0)
    C = Z @ Z.T / M.shape[1]
    lam = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def summarize(rho_r, rbp, rho_g, nonrbp_mask, n):
    out = {}
    order = np.argsort(-np.abs(rho_r))
    absg = np.abs(rho_g[nonrbp_mask & np.isfinite(rho_g)])
    for g in FOCUS:
        if g in rbp:
            k = rbp.index(g); v = rho_r[k]
            out[g] = dict(rho=float(v), rank_abs_among_rbps=int(np.nonzero(order == k)[0][0]) + 1,
                          fraction_nonrbp_genes_with_larger_abs_rho=float((absg >= abs(v)).mean()))
    top = [dict(rbp=rbp[k], rho=float(rho_r[k])) for k in order[:15]]
    best = float(np.abs(rho_r).max())
    return dict(n=n, focus=out, top15_rbps=top,
                best_rbp_abs_rho=best, nonrbp_abs_rho_q95=float(np.quantile(absg, 0.95)), nonrbp_abs_rho_q99=float(np.quantile(absg, 0.99)),
                nonrbp_abs_rho_max=float(absg.max()), fraction_nonrbp_genes_above_best_rbp=float((absg >= best).mean()),
                mean_abs_rho_rbps=float(np.nanmean(np.abs(rho_r))), mean_abs_rho_nonrbp=float(absg.mean()),
                ks_rbp_vs_nonrbp_abs_rho_p=float(stats.ks_2samp(np.abs(rho_r[np.isfinite(rho_r)]), absg).pvalue),
                nominal_p_threshold_rho_at_n=float(stats.t.ppf(0.975, n - 2) / np.sqrt(n - 2 + stats.t.ppf(0.975, n - 2) ** 2)) if n > 3 else None)


def main():
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load(); del F
    n = len(ct); train_ct = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    rbp = list(e["rbp_names"]); rbp_ids = list(e["rbp_ids"]); Er = e["log_cpm"][:n].astype(np.float64)
    ge = np.load(R2 / "condition/gene_expression.npz", allow_pickle=True)
    genes = np.array(ge["genes"]); Eg = ge["log_cpm"][:n].astype(np.float64)
    nonrbp = ~np.isin(genes, rbp_ids)
    h = np.load(R2 / "diag/half_counts.npz")
    gi = np.nonzero(sites.gene.values == GENE)[0]; gi = gi[np.argsort(sites.pos.values[gi])]
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    res = {"embryo_cell_types": {}}; tabs = []
    seen = set()
    for i in gi:
        if not (EPS <= pooled[i] <= 1 - EPS):
            continue
        cells = np.nonzero(train_ct & (N[i] >= MIN_N))[0]
        key = f"{sites.type.values[i]} {int(sites.pos.values[i])}"
        sig = tuple(np.round(R[i, cells], 3)) + tuple(np.round(N[i, cells], 3))
        if len(cells) < 8:
            res["embryo_cell_types"][key] = dict(n=len(cells), note="fewer than 8 training cell types with >= 30 spanning reads")
            continue
        if sig in seen:
            res["embryo_cell_types"][key] = dict(n=len(cells), note="identical counts to a site listed above (same transcripts)")
            continue
        seen.add(sig)
        y = logit_u(R[i, cells], N[i, cells]); u = R[i, cells] / N[i, cells]
        # gene expression: keep genes expressed in these cell types (non-constant)
        Xg = Eg[cells]; ok = Xg.std(0) > 0
        rho_r = rank_corr(y, Er[cells]); rho_g = np.full(len(genes), np.nan); rho_g[ok] = rank_corr(y, Xg[:, ok])
        d = summarize(rho_r, rbp, rho_g, nonrbp & ok, len(cells))
        d["top10_genes_all"] = [dict(gene=str(genes[k]), rho=float(rho_g[k]), is_rbp=bool(not nonrbp[k]))
                                for k in np.argsort(-np.nan_to_num(np.abs(rho_g)))[:10]]
        # reliability
        hr, hn = h["R"][cells, :, i].astype(np.float64), h["N"][cells, :, i].astype(np.float64)
        okh = (hn >= 10).all(1)
        y1, y2 = logit_u(hr[okh, 0], hn[okh, 0]), logit_u(hr[okh, 1], hn[okh, 1])
        r_half = float(np.corrcoef(y1, y2)[0, 1]) if okh.sum() >= 5 and y1.std() > 0 and y2.std() > 0 else None
        pbar = R[i, cells].sum() / N[i, cells].sum()
        noise = np.mean(pbar * (1 - pbar) / N[i, cells]); var = np.var(u, ddof=1)
        # within-system clustering of usage (intra-class correlation) and design effect
        s = ct.system.values[cells]; grp = pd.Series(y).groupby(s)
        k_bar = len(cells) / grp.ngroups
        msb = (grp.size() * (grp.mean() - y.mean()) ** 2).sum() / max(grp.ngroups - 1, 1)
        msw = sum(((v - v.mean()) ** 2).sum() for _, v in grp) / max(len(cells) - grp.ngroups, 1)
        icc = float(max((msb - msw) / (msb + (k_bar - 1) * msw), 0)) if msb + (k_bar - 1) * msw > 0 else 0.0
        mi = list(genes).index(GENE)
        d.update(rho_usage_vs_spanning_reads=float(stats.spearmanr(y, N[i, cells]).correlation),
                 rho_usage_vs_MAP2_log_cpm=float(stats.spearmanr(y, Eg[cells, mi]).correlation),
                 fraction_cell_types_with_zero_using_reads=float((R[i, cells] == 0).mean()),
                 cell_types_N150=int((N[i, cells] >= 150).sum()), systems=sorted(set(s)), n_systems=int(grp.ngroups),
                 usage_range=[float(u.min()), float(u.max())], usage_median=float(np.median(u)),
                 split_half_logit_corr=r_half, split_half_cell_types=int(okh.sum()),
                 usage_variance_across_cell_types=float(var), expected_binomial_noise_variance=float(noise),
                 fraction_variance_above_noise=float(max(var - noise, 0) / var) if var > 0 else None,
                 participation_ratio_rbp_expression=participation_ratio(Er[cells]),
                 participation_ratio_all_genes=participation_ratio(Xg[:, ok]),
                 icc_usage_within_system=icc, design_effect_n_eff=float(len(cells) / (1 + (k_bar - 1) * icc)))
        res["embryo_cell_types"][key] = d
        tabs.append(pd.DataFrame(dict(site=key, rbp=rbp, rho=rho_r)))
    if tabs:
        pd.concat(tabs).to_csv(OUT / "assoc_rbp_embryo.tsv", sep="\t", index=False)
    # participation ratio over all 117 training cell types (context)
    res["participation_ratio_rbp_expression_all_training_cell_types"] = participation_ratio(Er[train_ct])

    # ---------- B) read-level neuron vs neural progenitor contrast ----------
    conds = list(e["conditions"]); sysrow = {c.split(":", 1)[1]: conds.index(c) for c in conds if c.startswith("system:")}
    lfc = e["log_cpm"][sysrow["neuron"]] - e["log_cpm"][sysrow["neural progenitor"]]
    order = np.argsort(-lfc)
    res["neuron_minus_neural_progenitor_rbp_log_cpm"] = dict(
        top15_up_in_neuron=[dict(rbp=rbp[k], diff=float(lfc[k])) for k in order[:15]],
        top10_down_in_neuron=[dict(rbp=rbp[k], diff=float(lfc[k])) for k in order[::-1][:10]],
        focus={g: dict(diff=float(lfc[rbp.index(g)]), rank_up=int(np.nonzero(order == rbp.index(g))[0][0]) + 1) for g in FOCUS if g in rbp},
        n_rbps_up_by_more_than_0_5=int((lfc > 0.5).sum()))
    rc = pd.read_csv(OUT / "read_classes.tsv", sep="\t")
    rc["inc"] = (rc.cls == "canonical donor 209,696,350") | (rc.into_long_exon_acceptor > 0); rc["skip"] = rc.cls.str.startswith("skips")
    ps = rc.groupby("system")[["inc", "skip"]].sum(); ps = ps[(ps.inc + ps.skip) >= 10]
    ps["inclusion"] = ps.inc / (ps.inc + ps.skip)
    ps["NOVA1_log_cpm"] = [float(e["log_cpm"][sysrow[s], rbp.index("NOVA1")]) if s in sysrow else np.nan for s in ps.index]
    ps["NOVA2_log_cpm"] = [float(e["log_cpm"][sysrow[s], rbp.index("NOVA2")]) if s in sysrow else np.nan for s in ps.index]
    res["read_level_inclusion_by_system_with_NOVA"] = ps.reset_index().to_dict("records")

    # ---------- C) GTEx ----------
    gtx = pd.read_csv(OUT / "gtex_long_exon.tsv", sep="\t")
    with gzip.open(GTEX_TPM, "rt") as f:
        f.readline(); f.readline(); tpm = pd.read_csv(f, sep="\t")
    tpm["gid"] = tpm.Name.str.split(".").str[0]
    tpm = tpm[~tpm.Name.str.contains("_PAR_Y")].drop_duplicates("gid").set_index("gid")
    tissues = list(gtx.tissue)
    T = np.log1p(tpm[tissues].to_numpy(np.float64).T)  # [tissues, genes]
    expressed = (tpm[tissues].to_numpy() >= 1).any(1)
    gid = np.array(tpm.index); is_rbp = np.isin(gid, rbp_ids)
    rbp_cols = [list(gid).index(r) if r in set(gid) else -1 for r in rbp_ids]
    res["gtex"] = {}
    for name, sel in (("all_tissues", (gtx.acceptor_side_reads + gtx.skipping_reads >= 50).values),
                      ("brain_regions_only", gtx.brain.values & ((gtx.acceptor_side_reads + gtx.skipping_reads) >= 50).values)):
        inc = gtx.inclusion_acceptor_side.values[sel]
        y = np.log(np.clip(inc, EPS, 1 - EPS) / (1 - np.clip(inc, EPS, 1 - EPS)))
        Xt = T[sel]; ok = expressed & (Xt.std(0) > 0)
        rho_all = np.full(len(gid), np.nan); rho_all[ok] = rank_corr(y, Xt[:, ok])
        rho_r = np.array([rho_all[c] if c >= 0 else np.nan for c in rbp_cols])
        d = summarize(np.nan_to_num(rho_r), rbp, rho_all, ok & ~is_rbp, int(sel.sum()))
        d["tissues"] = list(np.array(tissues)[sel]); d["inclusion"] = [float(x) for x in inc]
        d["participation_ratio_all_genes"] = participation_ratio(Xt[:, ok])
        d["top10_genes_all"] = [dict(gene=str(tpm.Description.values[k]), rho=float(rho_all[k]), is_rbp=bool(is_rbp[k]))
                                for k in np.argsort(-np.nan_to_num(np.abs(rho_all)))[:10]]
        if name == "brain_regions_only":
            d["NOVA1_tpm"] = dict(zip(d["tissues"], [float(x) for x in tpm.loc[rbp_ids[rbp.index("NOVA1")], d["tissues"]]]))
            d["NOVA2_tpm"] = dict(zip(d["tissues"], [float(x) for x in tpm.loc[rbp_ids[rbp.index("NOVA2")], d["tissues"]]]))
        res["gtex"][name] = d
        pd.DataFrame(dict(rbp=rbp, rho=rho_r)).to_csv(OUT / f"assoc_rbp_gtex_{name}.tsv", sep="\t", index=False)
    (OUT / "assoc.json").write_text(json.dumps(res, indent=1, default=float))

    # ---------- print ----------
    def show(tag, d):
        if "focus" not in d:
            print(f"{tag}: {d}"); return
        print(f"{tag}: n {d['n']}" + (f", systems {d.get('n_systems')}, split-half r {d.get('split_half_logit_corr')}, var above noise {d.get('fraction_variance_above_noise')}, "
                                      f"PR(RBP) {d.get('participation_ratio_rbp_expression')}, PR(all genes) {d.get('participation_ratio_all_genes')}, ICC {d.get('icc_usage_within_system')}, n_eff {d.get('design_effect_n_eff')}, "
                                      f"rho(usage, spanning reads) {d.get('rho_usage_vs_spanning_reads')}, rho(usage, MAP2 expression) {d.get('rho_usage_vs_MAP2_log_cpm')}, zero-read fraction {d.get('fraction_cell_types_with_zero_using_reads')}" if 'n_systems' in d else ""))
        print(f"   NOVA1 {d['focus']['NOVA1']}  NOVA2 {d['focus']['NOVA2']}")
        print(f"   best RBP |rho| {d['best_rbp_abs_rho']:.3f}; non-RBP |rho| q95 {d['nonrbp_abs_rho_q95']:.3f} q99 {d['nonrbp_abs_rho_q99']:.3f} max {d['nonrbp_abs_rho_max']:.3f}; "
              f"fraction non-RBP above best RBP {d['fraction_nonrbp_genes_above_best_rbp']:.4f}; mean |rho| RBP {d['mean_abs_rho_rbps']:.3f} vs non-RBP {d['mean_abs_rho_nonrbp']:.3f}; nominal |rho| for p<0.05 {d['nominal_p_threshold_rho_at_n']}")
        print("   top RBPs:", ", ".join(f"{x['rbp']} {x['rho']:+.2f}" for x in d["top15_rbps"]))
        print("   top genes:", ", ".join(f"{x['gene']}{'*' if x['is_rbp'] else ''} {x['rho']:+.2f}" for x in d["top10_genes_all"]))
        print("   focus:", ", ".join(f"{g} {v['rho']:+.2f} (rank {v['rank_abs_among_rbps']}, nonRBP above {v['fraction_nonrbp_genes_with_larger_abs_rho']:.2f})" for g, v in d["focus"].items()))
    for k, d in res["embryo_cell_types"].items():
        show(f"embryo {k}", d)
    print("participation ratio over all training cell types:", res["participation_ratio_rbp_expression_all_training_cell_types"])
    print("neuron - NPC:", json.dumps(res["neuron_minus_neural_progenitor_rbp_log_cpm"]["focus"]), "n up > 0.5:", res["neuron_minus_neural_progenitor_rbp_log_cpm"]["n_rbps_up_by_more_than_0_5"])
    print("   top up:", ", ".join(f"{x['rbp']} {x['diff']:+.2f}" for x in res["neuron_minus_neural_progenitor_rbp_log_cpm"]["top15_up_in_neuron"]))
    print(ps)
    for k, d in res["gtex"].items():
        show(f"GTEx {k}", d)
        print("   PR all genes", d["participation_ratio_all_genes"])
    print("brain NOVA1 TPM:", res["gtex"]["brain_regions_only"].get("NOVA1_tpm"))
    print("brain NOVA2 TPM:", res["gtex"]["brain_regions_only"].get("NOVA2_tpm"))
    print("brain inclusion:", dict(zip(res["gtex"]["brain_regions_only"]["tissues"], np.round(res["gtex"]["brain_regions_only"]["inclusion"], 3))))


if __name__ == "__main__":
    main()
