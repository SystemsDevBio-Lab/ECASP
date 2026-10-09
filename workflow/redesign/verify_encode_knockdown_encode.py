#!/usr/bin/env python3
"""Verifier for the ENCODE knockdown test (explain_encode_kd.py / explain_encode_specificity.py), independent code.

a) Knockdown side and sign, from the raw rMATS tables: among significant SE events (FDR < 0.05, |IncLevelDifference| >
   0.05, >= 20 junction reads per sample) of PTBP1 and HNRNPC knockdowns (both mainly repress exons), the fraction with
   IncLevel1 > IncLevel2; PTBP2's 34-nt exon (repressed by PTBP1) dPSI.
b) Coordinate mapping: for the raw PTBP1 K562 table, Ensembl GeneID of each event versus the gene of the matched site
   in our site table (via events_se.tsv.gz keys).
c) Main number recomputed: in-silico knockdown via the model forward pass (2 SD on the cell-type entry, matched cell
   types averaged, exon = mean of cassette acceptor and donor, models that never saw the chromosome, 3 seeds), Spearman
   (scipy) with dPSI = psi1 - psi2 over significant events; true-RBP percentile among the 356.
d) Data specificity: same RBP in the other line versus other-line knockdowns of other RBPs.
Output: R2/explain/verify/verify_encode_knockdown_encode.json
Usage: python -I verify_encode_knockdown_encode.py --gpu 1   (parses untrusted downloaded tables)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon, rankdata

sys.path.insert(0, "/home1/xyf/project/github/ECASP_release/workflow/redesign")
from round2_train import Deviation, FOLDS, R2  # noqa: E402

KD = R2 / "explain/encode_kd"; EXT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/external/encode_kd")
MATCH = {"HepG2": ["endoderm_hepatocyte-1", "endoderm_hepatocyte-2"], "K562": ["blood_erythroid", "blood_megakaryocyte"]}


def nums(s):
    return [float(x) for x in str(s).split(",") if x not in ("NA", "nan", "")]


def raw_sign(acc):
    d = pd.read_csv(EXT / "rmats" / acc / "SE.MATS.JunctionCountOnly.txt", sep="\t"); d = d.loc[:, ~d.columns.duplicated()]
    r1 = d.IJC_SAMPLE_1.map(lambda s: sum(nums(s))) + d.SJC_SAMPLE_1.map(lambda s: sum(nums(s)))
    r2 = d.IJC_SAMPLE_2.map(lambda s: sum(nums(s))) + d.SJC_SAMPLE_2.map(lambda s: sum(nums(s)))
    p1 = d.IncLevel1.map(lambda s: np.mean(nums(s)) if nums(s) else np.nan); p2 = d.IncLevel2.map(lambda s: np.mean(nums(s)) if nums(s) else np.nan)
    sig = (d.FDR < 0.05) & (d.IncLevelDifference.abs() > 0.05) & (r1 >= 20) & (r2 >= 20)
    sym = d.geneSymbol.astype(str).str.strip('"')
    ptbp2 = d[(sym == "PTBP2") & ((d.exonEnd - d.exonStart_0base) == 34)]
    return dict(n_sig=int(sig.sum()), frac_psi1_gt_psi2=float((p1[sig] > p2[sig]).mean()),
                incleveldiff_equals_psi1_minus_psi2_corr=float(np.corrcoef(d.IncLevelDifference[sig], (p1 - p2)[sig])[0, 1]),
                ptbp2_34nt_exon=[dict(psi1=round(float(p1[i]), 3), psi2=round(float(p2[i]), 3), fdr=float(d.FDR[i]), reads1=float(r1[i]), reads2=float(r2[i]))
                                 for i in ptbp2.index if r1[i] + r2[i] > 0][:3]), d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    X = pd.read_csv(KD / "experiments.tsv", sep="\t")
    out = {"sign": {}}
    raw_ptbp1_k562 = None
    for tgt in ("PTBP1", "HNRNPC"):
        for _, r in X[(X.target == tgt) & (X.assay == "shRNA RNA-seq")].iterrows():
            s, d = raw_sign(r.accession); out["sign"][f"{tgt} {r.cell}"] = s
            if tgt == "PTBP1" and r.cell == "K562":
                raw_ptbp1_k562 = d

    # b) coordinate mapping via gene IDs
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    E = pd.read_csv(KD / "events_se.tsv.gz", sep="\t")
    cols = ["chr", "strand", "exonStart_0base", "exonEnd", "upstreamES", "upstreamEE", "downstreamES", "downstreamEE"]
    m = raw_ptbp1_k562.merge(E, on=cols, how="inner")
    gid = m.GeneID.astype(str).str.strip('"').str.split(".").str[0]
    ok = m.cas_acc_site >= 0
    out["mapping_gene_check"] = dict(raw_rows=len(raw_ptbp1_k562), merged=len(m), acc_matched=int(ok.sum()),
                                     acc_gene_equal=float((sites.gene.values[m.cas_acc_site[ok]] == gid[ok].values).mean()),
                                     don_gene_equal=float((sites.gene.values[m.cas_don_site[m.cas_don_site >= 0]] == gid[m.cas_don_site >= 0].values).mean()))

    # c) main number
    o = np.load(KD / "obs_se.npz", allow_pickle=True); O = pd.DataFrame({k: o[k] for k in o.files if k != "gene"})
    O["dpsi"] = O.psi1 - O.psi2
    O["ok"] = (O.ijc1 + O.sjc1 >= 20) & (O.ijc2 + O.sjc2 >= 20) & O.dpsi.notna()
    O["sig"] = O.ok & (O.fdr < 0.05) & (O.pval < 0.05) & (O.dpsi.abs() > 0.05)
    S = O[O.sig]
    Ei = E.set_index("event")
    ev = np.unique(S.event.values); acc = Ei.loc[ev, "cas_acc_site"].values.astype(int); don = Ei.loc[ev, "cas_don_site"].values.astype(int)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); nct = len(ct); ctl = list(ct.cell_type)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    conds = list(e["conditions"]); Z = e["z"].astype(np.float32)
    xs = np.stack([Z[conds.index(f"system:{s}")] for s in ct.system.values]); Xc = np.concatenate([xs, Z[:nct] - xs], 1)
    systems = sorted(set(ct.system.values)); sys_idx = np.array([systems.index(s) for s in ct.system.values])
    cells = MATCH["HepG2"] + MATCH["K562"]; ci = [ctl.index(c) for c in cells]
    cfg = []
    for c in ci:
        for r in range(nr):
            x = Xc[c].copy(); x[nr + r] -= 2.0; cfg.append(x)
    cfg = torch.as_tensor(np.array(cfg, np.float32), device=dev); base = torch.as_tensor(Xc[ci], device=dev)
    F = np.load(R2 / "embed/site_features.npy", mmap_mode="r")
    chrom = sites.chrom.values; split = sites.split.values
    def fold(c):
        for f, cs in FOLDS.items():
            if c in cs:
                return f
        return -1
    efold = np.array([fold(c) for c in chrom[acc]]); assert (efold == np.array([fold(c) for c in chrom[don]])).all()
    assert all(split[a] != "train" for a, f in zip(acc, efold) if f == -1)
    P = np.zeros((len(ev), len(ci), nr))
    for f in sorted(set(efold)):
        rows = np.nonzero(efold == f)[0]
        fit = np.nonzero((split == "train") & ~np.isin(chrom, FOLDS[f]))[0] if f >= 0 else np.nonzero(split == "train")[0]
        Ff = np.asarray(F[fit]).reshape(len(fit), -1).astype(np.float64); mu, sd = Ff.mean(0), Ff.std(0) + 1e-6; del Ff
        fa = torch.as_tensor(((np.asarray(F[acc[rows]]).reshape(len(rows), -1) - mu) / sd).astype(np.float32), device=dev)
        fd = torch.as_tensor(((np.asarray(F[don[rows]]).reshape(len(rows), -1) - mu) / sd).astype(np.float32), device=dev)
        for seed in (1, 2, 3):
            path = R2 / "runs" / (f"film_embed_fold{f}_seed{seed}_v2.pt" if f >= 0 else f"film_embed_fold-1_seed{seed}_final2.pt")
            mdl = Deviation("film", 384, Xc.shape[1], nct, len(systems), sys_idx).to(dev)
            mdl.load_state_dict(torch.load(path, map_location=dev)); mdl.eval()
            with torch.no_grad():
                for fe in (fa, fd):
                    d = (mdl(fe, cfg).reshape(len(rows), len(ci), nr) - mdl(fe, base)[:, :, None]).double().cpu().numpy()
                    P[rows] += d / 6.0
        print("fold", f, len(rows), flush=True)
    evi = {v: i for i, v in enumerate(ev)}
    recs = []
    for k, row in X.iterrows():
        if row.target not in rbp:
            continue
        sub = S[S.file_index == k]
        if len(sub) < 20:
            continue
        r = rbp.index(row.target); ii = np.array([evi[v] for v in sub.event.values]); y = sub.dpsi.values
        cc = [cells.index(c) for c in MATCH[row.cell]]
        Pm = P[ii][:, cc].mean(1)  # [n, nr]
        rho = np.array([spearmanr(y, Pm[:, q])[0] for q in range(nr)])
        oth = np.delete(rho, r)
        recs.append(dict(target=row.target, cell=row.cell, assay=row.assay, n=len(sub), rho=rho[r], pct=float((oth < rho[r]).mean()),
                         scale_pred=float(np.median(np.abs(Pm[:, r])))))
    T = pd.DataFrame(recs); sh = T[T.assay == "shRNA RNA-seq"]
    out["main"] = dict(shRNA_experiments=len(sh), rbps=int(sh.target.nunique()), rho_mean=float(sh.rho.mean()), rho_median=float(sh.rho.median()),
                       wilcoxon_p=float(wilcoxon(sh.rho).pvalue), pct_mean=float(sh.pct.mean()), pct_wilcoxon_p=float(wilcoxon(sh.pct - 0.5).pvalue),
                       frac_top10=float((sh.pct >= 0.9).mean()), median_abs_pred_exon_change=float(sh.scale_pred.median()),
                       crispr_experiments=int((T.assay == "CRISPR RNA-seq").sum()))
    # compare with theirs
    theirs = pd.read_csv(KD / "per_experiment.tsv", sep="\t"); theirs = theirs[theirs.n_sig >= 20]
    mm = sh.merge(theirs[["target", "cell", "assay", "n_sig", "ct_spearman", "ct_percentile"]], on=["target", "cell", "assay"])
    mm = mm[mm.n == mm.n_sig]
    out["main"]["agreement_with_per_experiment_tsv"] = dict(n=len(mm), max_abs_rho_diff=float((mm.rho - mm.ct_spearman).abs().max()),
                                                            max_abs_pct_diff=float((mm.pct - mm.ct_percentile).abs().max()))

    # d) data specificity
    Ok = O[O.ok]
    piv = Ok.pivot_table(index="event", columns="file_index", values="dpsi")
    rows = []
    for k, row in X.iterrows():
        sub = S[S.file_index == k]
        if len(sub) < 20:
            continue
        partners = X.index[(X.cell != row.cell) & (X.target == row.target)].tolist()
        if not partners:
            continue
        others = X.index[(X.cell != row.cell) & (X.target != row.target)].tolist()
        y = sub.set_index("event").dpsi
        def rho_with(j):
            if j not in piv.columns:
                return np.nan
            x = piv[j].reindex(y.index); mk = x.notna().values
            return spearmanr(y.values[mk], x.values[mk])[0] if mk.sum() >= 20 else np.nan
        same = np.nanmean([rho_with(j) for j in partners])
        oth = np.array([rho_with(j) for j in others]); oth = oth[~np.isnan(oth)]
        if np.isnan(same):
            continue
        rows.append(dict(same=same, oth=oth.mean(), pct=float((oth < same).mean())))
    D = pd.DataFrame(rows)
    out["data_specificity"] = dict(n=len(D), same_mean=float(D.same.mean()), others_mean=float(D.oth.mean()), pct_mean=float(D.pct.mean()),
                                   frac_top1=float((D.pct >= 0.99).mean()), wilcoxon_p=float(wilcoxon(D.pct - 0.5).pvalue))
    p = R2 / "explain/verify/verify_encode_knockdown_encode.json"; p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
