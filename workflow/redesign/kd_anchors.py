#!/usr/bin/env python3
"""RBP knockdown anchors: measured splicing changes after knocking down one RBP, mapped onto our sites, to train and
test RBP-specific effects of the deviation part.

Sources
  ENCODE shRNA and CRISPR knockdowns in HepG2 and K562 (rMATS skipped-exon events, mapped to our sites by
  explain_encode_events.py: R2/explain/encode_kd/obs_se.npz, events_se.tsv.gz, experiments.tsv). Sample 1 is the
  knockdown; experiments are kept when the target's own junction-read fraction drops (ratio < 0.9). Per event with
  >= 20 junction reads in each sample: change of logit exon inclusion (clipped to [0.02, 0.98]), assigned to the cassette
  exon's acceptor and donor. Matched cell types: HepG2 -> hepatocyte types, K562 -> erythroid and megakaryocyte.
  NOVA2 siRNA knockdown in human neural stem cells (GEO GSE138766, Mattioli et al. 2020, LeafCutter intron table,
  hg19), lifted to GRCh38 with the UCSC chain. Per LeafCutter cluster and site: usage = sum of the PSI of the cluster's
  introns that use the site, in knockdown and in control; change of logit usage. Matched cell types: neural progenitor
  training cell types. Sites are matched to sites.tsv by chromosome, type and position (strand from the site table).
Knockdown size in the condition's z units: delta = (ln(1 + rho CPM) - ln(1 + CPM)) / SD, with CPM the target's mean
CPM over the matched cell types, SD its SD of ln(1 + CPM) over training cell types, and rho the measured remaining
fraction (ENCODE: target junction-read ratio; NOVA2 siRNA: 0.3, assumed).
Weights: n / (n + 50) with n the smaller sample's junction reads (ENCODE); NOVA2: 1 for clusters with adjusted
p < 0.05, else 0.3.
Output: R2/kd_anchors/anchors.npz (exp, site, dlogit, weight, significant) and experiments.tsv.
Usage: python -I kd_anchors.py <nova2_leafcutter.tsv>   (the TSV converted from the GEO xlsx; untrusted data)
"""
import sys
from pathlib import Path

sys.path.insert(0, "/home1/xyf/project/github/ECASP_release/workflow/redesign")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from explain_encode_events import Chain, CHAIN  # noqa: E402

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "kd_anchors"
EPS = 0.02
MATCH = {"HepG2": ["endoderm_hepatocyte-1", "endoderm_hepatocyte-2"], "K562": ["blood_erythroid", "blood_megakaryocyte"]}


def lg(p):
    p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    train = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); lc = e["log_cpm"][:n]
    sd = lc[train].std(0) + 1e-6
    ctn = list(ct.cell_type)

    def delta_z(r, cells, rho):
        j = rbp.index(r); cpm = np.expm1(lc[cells, j]).mean()
        return float((np.log1p(rho * cpm) - np.log1p(cpm)) / sd[j])

    exps, anchors = [], []
    # ---- ENCODE
    ex = pd.read_csv(R2 / "explain/encode_kd/experiments.tsv", sep="\t")
    ev = pd.read_csv(R2 / "explain/encode_kd/events_se.tsv.gz", sep="\t")
    acc, don = ev.set_index("event").cas_acc_site, ev.set_index("event").cas_don_site
    O = np.load(R2 / "explain/encode_kd/obs_se.npz", allow_pickle=True)
    O = pd.DataFrame({k: O[k] for k in ("file_index", "event", "psi1", "psi2", "pval", "fdr", "ijc1", "sjc1", "ijc2", "sjc2")})
    for _, x in ex.iterrows():
        if x.target not in rbp or not (x.target_frac_ratio_s1_over_s2 < 0.9):
            continue
        d = O[O.file_index == x.file_index]
        n1, n2 = d.ijc1 + d.sjc1, d.ijc2 + d.sjc2
        d = d[(n1 >= 20) & (n2 >= 20) & np.isfinite(d.psi1) & np.isfinite(d.psi2)]
        a, b = acc.reindex(d.event).values, don.reindex(d.event).values
        ok = (a >= 0) & (b >= 0); d = d[ok]; a, b = a[ok].astype(int), b[ok].astype(int)
        if len(d) < 50:
            continue
        cells = [ctn.index(c) for c in MATCH[x.cell]]
        k = len(exps)
        exps.append(dict(exp=k, source=f"ENCODE {x.assay.split()[0]}", accession=x.accession, rbp=x.target, rbp_index=rbp.index(x.target),
                         cell=x.cell, cells=",".join(map(str, cells)), rho=float(x.target_frac_ratio_s1_over_s2),
                         delta_z=delta_z(x.target, cells, float(x.target_frac_ratio_s1_over_s2))))
        dl = lg(d.psi1.values) - lg(d.psi2.values); w = np.minimum(n1[d.index], n2[d.index]).values; w = w / (w + 50.0)
        sig = ((d.fdr < 0.05) & (d.pval < 0.05) & (np.abs(d.psi1 - d.psi2) > 0.05)).values
        for s_ in (a, b):
            anchors.append(np.stack([np.full(len(d), k), s_, dl, w, sig], 1))
    # ---- NOVA2 (GSE138766)
    lcf = pd.read_csv(sys.argv[1], sep="\t")
    chain = Chain(CHAIN)
    parts = lcf.intron.str.split(":", expand=True); lcf["chrom"], lcf["s19"], lcf["e19"], lcf["clu"] = parts[0], parts[1].astype(int), parts[2].astype(int), parts[3]
    site_id = {(c, t, int(p)): i for i, (c, t, p) in enumerate(zip(sites.chrom, sites.type, sites.pos))}
    strand_of = dict(zip(zip(sites.chrom, sites.type, sites.pos), sites.strand))

    def lift_many(chroms, pos1):  # 1-based hg19 -> 1-based hg38, same chromosome only (vectorised per chromosome)
        chroms = np.asarray(chroms); pos1 = np.asarray(pos1, dtype=np.int64); out = np.full(len(pos1), -1, np.int64)
        for c in np.unique(chroms):
            m = chroms == c
            qc, qp, fl = chain.lift(c, pos1[m] - 1)
            out[m] = np.where((qc == c) & (qp >= 0), qp + 1, -1)
        return out

    def is_site(c, p):
        return (c, "donor", p) in site_id or (c, "acceptor", p) in site_id

    # LeafCutter intron coordinates: pick the convention that best matches our site table
    best = None
    sub = lcf.sample(min(4000, len(lcf)), random_state=0)
    for ds, de in ((-1, 0), (-1, 1), (0, 0), (0, 1), (-1, -1)):
        a, b = lift_many(sub.chrom, sub.s19 + ds), lift_many(sub.chrom, sub.e19 + de)
        hit = sum(1 for c, x, y in zip(sub.chrom, a, b) if x > 0 and y > 0 and is_site(c, int(x)) and is_site(c, int(y)))
        if best is None or hit > best[0]:
            best = (hit, ds, de)
    print("LeafCutter convention (left offset, right offset, matched of 4000):", best[1], best[2], best[0], flush=True)
    _, ds, de = best
    lcf["L"] = lift_many(lcf.chrom, lcf.s19 + ds); lcf["Rr"] = lift_many(lcf.chrom, lcf.e19 + de)
    lcf = lcf[(lcf.L > 0) & (lcf.Rr > 0)]
    npc = list(np.nonzero((ct.system.values == "neural progenitor") & train)[0])
    k = len(exps)
    exps.append(dict(exp=k, source="GSE138766 siRNA", accession="GSE138766", rbp="NOVA2", rbp_index=rbp.index("NOVA2"), cell="hNSC",
                     cells=",".join(map(str, npc)), rho=0.3, delta_z=delta_z("NOVA2", npc, 0.3)))
    rows = []
    for clu, g in lcf.groupby("clu"):
        padj = float(g["p.adjust"].iloc[0]) if np.isfinite(g["p.adjust"].iloc[0]) else 1.0
        use = {}
        for L_, R_, p_kd, p_ct in zip(g.L.astype(int), g.Rr.astype(int), g.NOVA2, g.other):
            c = g.chrom.iloc[0]
            for pos in (L_, R_):
                for t in ("donor", "acceptor"):
                    i = site_id.get((c, t, pos))
                    if i is not None:
                        u = use.setdefault(i, [0.0, 0.0]); u[0] += p_kd; u[1] += p_ct
        for i, (ukd, uct) in use.items():
            rows.append((k, i, lg(ukd) - lg(uct), 1.0 if padj < 0.05 else 0.3, padj < 0.05))
    if rows:
        anchors.append(np.array(rows, dtype=float))
    A = np.concatenate(anchors)
    X = pd.DataFrame(exps)
    np.savez_compressed(OUT / "anchors.npz", exp=A[:, 0].astype(int), site=A[:, 1].astype(int), dlogit=A[:, 2].astype(np.float32),
                        weight=A[:, 3].astype(np.float32), significant=A[:, 4].astype(bool))
    X.to_csv(OUT / "experiments.tsv", sep="\t", index=False)
    print(f"experiments {len(X)} ({(X.source.str.startswith('ENCODE')).sum()} ENCODE), anchors {len(A)}, significant {int(A[:, 4].sum())}; "
          f"NOVA2 anchors {int((A[:, 0] == k).sum())} (significant {int(((A[:, 0] == k) & (A[:, 4] > 0)).sum())}), NOVA2 delta_z {exps[-1]['delta_z']:.2f}")
    m2 = sites.index[(sites.gene == "ENSG00000078018")].values
    sel = (A[:, 0] == k) & np.isin(A[:, 1], m2)
    for r in A[sel]:
        print("  MAP2 NOVA2 anchor:", sites.type[int(r[1])], sites.pos[int(r[1])], f"dlogit {r[2]:+.3f} weight {r[3]}")


if __name__ == "__main__":
    main()
