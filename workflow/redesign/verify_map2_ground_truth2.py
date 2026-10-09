#!/usr/bin/env python3
"""Second independent check of the MAP2 ground-truth analysis.
1. BAM: what the "inclusion" reads that splice into the long exon's acceptor but not out of its donor are (where they
   end); donor-side-only inclusion (canonical-donor reads vs skipping reads) per group; clustering by embryo;
   Cochran-Mantel-Haenszel test of neuron vs neural progenitor stratified by stage and by embryo.
2. MAP2-205 assigned reads and the label artifact.
3. GTEx: Spearman of logit inclusion with log1p median TPM, NOVA1/NOVA2/MAP2, all tissues and brain only.
4. Downloaded public files (data only): GSE138766 LeafCutter MAP2 junctions; GSE69710 NOVA1/NOVA2 clusters near mouse Map2.
Usage: python -I verify_map2_ground_truth2.py <download_dir>
Output: R2/explain/verify/map2_ground_truth2.json
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/verify"
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
DON = 209696350
ACC = (209692625, 209692637)


def cmh(tables):
    """tables: list of 2x2 [[a,b],[c,d]]; returns MH OR and CMH chi2 p (continuity corrected)"""
    num = den = sa = se = sv = 0.0
    for (a, b), (c, d) in tables:
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n; den += b * c / n
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        sa += a; se += r1 * c1 / n; sv += r1 * r2 * c1 * c2 / (n * n * (n - 1))
    chi = (abs(sa - se) - 0.5) ** 2 / sv if sv > 0 else np.nan
    return dict(MH_OR=num / den if den else None, chi2=chi, p=float(stats.chi2.sf(chi, 1)))


def bam_part(res):
    import pysam
    bam = pysam.AlignmentFile(BAM)
    rows = []
    for r in bam.fetch("chr2", 209423965, 209734118):
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        pos = r.reference_start; introns = []
        for op, ln in r.cigartuples:
            if op == 3:
                introns.append((pos + 1, pos + ln))
            if op in (0, 2, 3, 7, 8):
                pos += ln
        acc_in = any(b + 1 in ACC for a, b in introns)
        canon = any(a - 1 == DON for a, b in introns)
        skip = any(a - 1 < ACC[0] and b + 1 > DON for a, b in introns)
        g = lambda k: r.get_tag(k) if r.has_tag(k) else ""  # noqa: E731
        rows.append(dict(sys=g("XF"), emb=g("XE"), stage=g("XS"), tx=g("TX"), acc_in=acc_in, canon=canon, skip=skip,
                         start=r.reference_start + 1, end=r.reference_end, cover=r.reference_start + 1 <= DON <= r.reference_end))
    df = pd.DataFrame(rows)
    acc_only = df[df.acc_in & ~df.canon]
    res["acc_only_reads"] = len(acc_only)
    res["acc_only_end_inside_long_exon"] = int(((acc_only.end >= ACC[0]) & (acc_only.end < DON)).sum())
    res["acc_only_end_quantiles"] = [int(x) for x in np.quantile(acc_only.end, [0, .25, .5, .75, 1])] if len(acc_only) else []
    res["acc_only_tx"] = acc_only.tx.value_counts().head(8).to_dict()
    res["canon_tx"] = df[df.canon].tx.value_counts().head(8).to_dict()
    neural = ["neuron", "neural progenitor", "sensory neuron"]
    df["grp"] = [s if s in neural else "other" for s in df.sys]
    t = df.groupby("grp").agg(canon=("canon", "sum"), acc_only=("acc_in", lambda x: int((x & ~df.loc[x.index, "canon"]).sum())), skip=("skip", "sum"))
    res["by_group_canon_acconly_skip"] = t.astype(int).to_dict("index")
    a, b = int(t.loc["neuron", "canon"]), int(t.loc["neuron", "skip"]); c, d = int(t.loc["neural progenitor", "canon"]), int(t.loc["neural progenitor", "skip"])
    o, p = stats.fisher_exact([[a, b], [c, d]])
    res["donor_side_only_fisher_neuron_vs_npc"] = dict(table=[[a, b], [c, d]], OR=o, p=p, neuron=a / (a + b), npc=c / (c + d))
    # embryo clustering
    inf = df[(df.acc_in | df.canon | df.skip) & df.grp.isin(["neuron", "neural progenitor"])].copy()
    inf["inc"] = inf.acc_in | inf.canon
    res["neuron_inc_by_embryo"] = inf[inf.grp == "neuron"].groupby(["emb", "stage"]).agg(inc=("inc", "sum"), skip=("skip", "sum")).astype(int).reset_index().to_dict("records")
    res["npc_inc_by_embryo"] = inf[inf.grp == "neural progenitor"].groupby(["emb", "stage"]).agg(inc=("inc", "sum"), skip=("skip", "sum")).astype(int).reset_index().to_dict("records")
    for strat in ("stage", "emb"):
        tabs = []
        for s, gg in inf.groupby(strat):
            nn = gg[gg.grp == "neuron"]; pp = gg[gg.grp == "neural progenitor"]
            tabs.append([[int(nn.inc.sum()), int(nn.skip.sum())], [int(pp.inc.sum()), int(pp.skip.sum())]])
        res[f"cmh_neuron_vs_npc_by_{strat}"] = cmh(tabs)
    m = df.tx == "ENST00000392194"
    res["MAP2_205_reads"] = int(m.sum()); res["MAP2_205_cover_donor"] = int((m & df.cover).sum())
    res["MAP2_205_median_start"] = float(df.start[m].median())
    res["reads_total_gene"] = len(df)


def gtex_part(res):
    gl = pd.read_csv(R2 / "explain/map2_data/gtex_long_exon.tsv", sep="\t")
    with gzip.open(R2.parent / "external/gtex_v8_download/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz", "rt") as f:
        f.readline(); f.readline(); tpm = pd.read_csv(f, sep="\t")
    tpm = tpm.set_index("Description")
    I, S = gl.acceptor_side_reads.values, gl.skipping_reads.values
    out = {}
    for name, sel in (("all", (I + S) >= 50), ("brain", gl.brain.values & ((I + S) >= 50))):
        inc = I[sel] / (I[sel] + S[sel]); tis = gl.tissue.values[sel]
        r = {}
        for gname in ("NOVA1", "NOVA2", "MAP2", "ELAVL4", "RBFOX3", "SRRM4"):
            x = np.log1p(tpm.loc[gname, list(tis)].astype(float))
            if x.ndim > 1:
                x = x.iloc[0]
            r[gname] = float(stats.spearmanr(inc, x.values).correlation)
        out[name] = dict(n=int(sel.sum()), rho=r)
    res["gtex"] = out


def lit_part(res, dl):
    lc = pd.read_excel(dl / "GSE138766_NOVA2_vs_other_leafcutter_annotated_results.xlsx")
    m = lc[lc.genes.astype(str) == "MAP2"].copy()
    p = m.intron.str.split(":", expand=True)
    m["d38"] = p[1].astype(int) - 864724; m["a38"] = p[2].astype(int) - 864724; m["clu"] = p[3]
    keep = m[(m.d38 == 209680827) | (m.d38 == DON) | m.a38.isin(list(ACC))]
    res["leafcutter_columns"] = list(lc.columns)
    res["leafcutter_map2_long_exon_rows"] = keep.drop(columns=["intron"]).astype(str).to_dict("records")
    clus = {}
    for prot in ("NOVA1", "NOVA2"):
        rows = []
        for line in gzip.open(dl / f"GSE69710_{prot}_CLIP_clusters_BC2C10.bed.gz", "rt"):
            c, a, b, nm, sc, st = line.split()[:6]
            if c == "chr1" and st == "+" and 66200000 <= int(a) <= 66500000:
                rows.append((int(a) + 1, int(b), int(a) + 1 - 66416147))
        clus[prot] = dict(n=len(rows), nearest_offset_to_long_exon_donor=min((r[2] for r in rows), key=abs) if rows else None,
                          within_m500_p1000=sum(-500 <= r[2] <= 1000 for r in rows))
    res["clip"] = clus


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    if len(sys.argv) > 1:   # literature part only (needs openpyxl), separate output
        lit_part(res, Path(sys.argv[1])); fn = "map2_ground_truth2_lit.json"
    else:
        bam_part(res); gtex_part(res); fn = "map2_ground_truth2.json"
    s = json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    (OUT / fn).write_text(s); print(s)


if __name__ == "__main__":
    main()
