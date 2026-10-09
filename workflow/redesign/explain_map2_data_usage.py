#!/usr/bin/env python3
"""MAP2 variant chr2:209,696,351 G>T, model-independent ground truth, part 2: observed usage of the MAP2 sites.

a) Training labels (round2/usage/counts.npz via round2_train.load): for every MAP2 site, reads using it (R) and reads
   spanning it (N) per developmental system (pooled rows of counts.npz) and per cell type; usage R/N; cell types with
   N >= 30 and N >= 150; observed centred logit deviation (logit usage minus its mean over covered training cell types,
   as in training); whether the site counts as alternative (pooled usage in [0.02, 0.98]).
   Groups: neural progenitor, neuron, sensory neuron, all other systems.
b) Read-level inclusion of the long exon (from explain_map2_data_locus.py read_classes.tsv), junction reads only:
   reads splicing into the long exon's acceptor or out of its donor versus reads skipping it; Fisher tests neuron vs
   neural progenitor and neuron vs all non-neural systems; per stage.
c) GTEx v8 adult tissues: usage of the same sites (round2/gtex/gtex_counts.npz), and long-exon inclusion from junction
   reads (round2/gtex/junction_by_tissue.npz): inclusion = junctions into 209,692,625/209,692,637 or out of
   209,696,350; skipping = junctions from 209,680,827 to 209,696,542 or 209,700,277; brain vs other tissues. The GTEx
   junction table contains only junctions assigned to annotated genes; whether it contains a junction from the
   cryptic donor 209,696,349 is reported.
Output: R2/explain/map2_data/usage.json, usage_by_celltype.tsv, gtex_long_exon.tsv
Usage: python explain_map2_data_usage.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, R2, EPS, MIN_EVAL, MIN_MEAN  # noqa: E402

OUT = R2 / "explain/map2_data"
GENE, DONOR, CRYPTIC = "ENSG00000078018", 209696350, 209696349
NEURAL = ["neural progenitor", "neuron", "sensory neuron"]


def group_of(s):
    return s if s in NEURAL else "other systems"


def main():
    sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
    del F
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    conds = list(z["conditions"]); RS = z["site_reads"].astype(np.float64); NS = z["span_reads"].astype(np.float64)  # [160, sites]
    n = len(ct); train_ct = ~ct.held_out.values
    gi = np.nonzero(sites.gene.values == GENE)[0]
    gi = gi[np.argsort(sites.pos.values[gi])]
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1)
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    res = {"sites": {}}; rows = []
    systems = [c.split(":", 1)[1] for c in conds[n:]]
    for i in gi:
        p = int(sites.pos.values[i]); key = f"{sites.type.values[i]} {p}"
        d = dict(split=sites.split.values[i], n_using_transcripts=int(sites.n_using_transcripts.values[i]),
                 pooled_usage_training_cell_types=float(pooled[i]), alternative=bool(EPS <= pooled[i] <= 1 - EPS),
                 cell_types_N30=int((N[i] >= 30).sum()), cell_types_N150=int((N[i] >= MIN_EVAL).sum()))
        d["by_system"] = {s: dict(R=float(RS[n + k, i]), N=float(NS[n + k, i]),
                                  usage=float(RS[n + k, i] / NS[n + k, i]) if NS[n + k, i] > 0 else None)
                          for k, s in enumerate(systems)}
        grp = {}
        for g in NEURAL + ["other systems"]:
            m = np.array([group_of(s) == g for s in ct.system.values])
            r_, n_ = R[i, m].sum(), N[i, m].sum()
            ok30 = m & (N[i] >= 30)
            grp[g] = dict(R=float(r_), N=float(n_), usage=float(r_ / n_) if n_ > 0 else None,
                          cell_types_N30=int(ok30.sum()),
                          median_usage_cell_types_N30=float(np.median(R[i, ok30] / N[i, ok30])) if ok30.any() else None,
                          mean_centred_logit_deviation_N30=float(np.mean(L[i, ok30] - offset[i])) if ok30.any() and np.isfinite(offset[i]) else None)
        d["by_group"] = grp
        res["sites"][key] = d
        for c in range(n):
            if N[i, c] >= 30:
                rows.append(dict(site=key, cell_type=ct.cell_type.values[c], system=ct.system.values[c], held_out=bool(ct.held_out.values[c]),
                                 R=float(R[i, c]), N=float(N[i, c]), usage=float(R[i, c] / N[i, c]),
                                 centred_logit_deviation=float(L[i, c] - offset[i]) if np.isfinite(offset[i]) else np.nan,
                                 N150=bool(N[i, c] >= MIN_EVAL)))
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "usage_by_celltype.tsv", sep="\t", index=False)
    # donor of interest: per cell type, and neuron vs others test on cell-type usages
    t = tab[tab.site == f"donor {DONOR}"]
    if len(t):
        a = t[t.system == "neuron"].usage; b = t[~t.system.isin(NEURAL)].usage; c_ = t[t.system == "neural progenitor"].usage
        res["donor_209696350_celltype_tests"] = dict(
            neuron_n=len(a), neural_progenitor_n=len(c_), other_n=len(b),
            neuron_median=float(a.median()) if len(a) else None, neural_progenitor_median=float(c_.median()) if len(c_) else None,
            other_median=float(b.median()) if len(b) else None,
            mannwhitney_neuron_vs_neural_progenitor_p=float(stats.mannwhitneyu(a, c_).pvalue) if len(a) and len(c_) else None,
            mannwhitney_neuron_vs_other_p=float(stats.mannwhitneyu(a, b).pvalue) if len(a) and len(b) else None)

    # ---------- b) read-level junction inclusion ----------
    rc = pd.read_csv(OUT / "read_classes.tsv", sep="\t")
    rc["inc"] = (rc.cls == "canonical donor 209,696,350") | (rc.into_long_exon_acceptor > 0)
    rc["skip"] = rc.cls.str.startswith("skips")
    rc["grp"] = [group_of(s) for s in rc.system]
    jr = {}
    for g, d in list(rc.groupby("grp")) + [("all", rc)]:
        jr[g] = dict(inclusion_junction_reads=int(d.inc.sum()), skipping_reads=int(d.skip.sum()),
                     inclusion=float(d.inc.sum() / max(d.inc.sum() + d.skip.sum(), 1)),
                     canonical_donor_reads=int((d.cls == "canonical donor 209,696,350").sum()),
                     cryptic_209696349_reads=int((d.cls == "cryptic donor 209,696,349").sum()))
    def fisher(g1, g2):
        a = rc[rc.grp == g1]; b = rc[rc.grp == g2]
        tbl = [[int(a.inc.sum()), int(a.skip.sum())], [int(b.inc.sum()), int(b.skip.sum())]]
        o, p = stats.fisher_exact(tbl); return dict(table=tbl, odds_ratio=float(o), p=float(p))
    jr["fisher_neuron_vs_neural_progenitor"] = fisher("neuron", "neural progenitor")
    jr["fisher_neuron_vs_other_systems"] = fisher("neuron", "other systems")
    jr["fisher_neuron_vs_sensory_neuron"] = fisher("neuron", "sensory neuron")
    jr["by_stage"] = {s: dict(inc=int(d.inc.sum()), skip=int(d.skip.sum())) for s, d in rc.groupby("stage")}
    jr["by_stage_neuron"] = {s: dict(inc=int(d.inc.sum()), skip=int(d.skip.sum())) for s, d in rc[rc.system == "neuron"].groupby("stage")}
    res["read_level_long_exon_inclusion"] = jr
    # how many of the reads behind the training label actually reach the donor: the label counts every read assigned
    # to a transcript model that spans the donor, whatever part of the transcript the read itself covers
    rc["aligns_across_donor"] = (rc.start <= DONOR) & (rc.end >= DONOR)
    lab = res["sites"][f"donor {DONOR}"]["by_system"]
    res["label_reads_vs_reads_reaching_donor"] = {
        s: dict(label_spanning_reads=lab[s]["N"] if s in lab else None, bam_reads_in_locus=int(len(d)),
                bam_reads_aligned_across_donor=int(d.aligns_across_donor.sum()), bam_junction_informative=int((d.inc | d.skip).sum()))
        for s, d in rc.groupby("system")}
    m205 = rc.transcript == "ENST00000392194"
    res["reads_assigned_to_MAP2_205"] = dict(n=int(m205.sum()), aligned_across_donor=int((m205 & rc.aligns_across_donor).sum()),
                                             median_alignment_start=float(rc.start[m205].median()),
                                             note="MAP2-205 (a MAP2c-type transcript lacking the long exon) ends at 209,734,118; reads assigned to it are 3'-end fragments")

    # ---------- c) GTEx ----------
    g = np.load(R2 / "gtex/gtex_counts.npz", allow_pickle=True); tissues = list(g["tissues"])
    brain = np.array([x.startswith("Brain") for x in tissues])
    gt = {}
    for i in gi:
        key = f"{sites.type.values[i]} {int(sites.pos.values[i])}"
        u, s_ = g["site_reads"][:, i].astype(np.float64), g["span_reads"][:, i].astype(np.float64)
        gt[key] = dict(brain_usage_pooled=float(u[brain].sum() / max(s_[brain].sum(), 1)),
                       other_usage_pooled=float(u[~brain].sum() / max(s_[~brain].sum(), 1)),
                       brain_span_reads=float(s_[brain].sum()), other_span_reads=float(s_[~brain].sum()))
    res["gtex_site_usage"] = gt
    j = np.load(R2 / "gtex/junction_by_tissue.npz", allow_pickle=True)
    names = j["names"]; C = j["C"].astype(np.float64)
    parts = np.array([x.split("_") for x in names], dtype=object)
    chrom = np.array([p[0] for p in parts]); js = np.array([int(p[1]) for p in parts]); je = np.array([int(p[2]) for p in parts])
    on = chrom == "chr2"
    acc_m = on & np.isin(je + 1, [209692625, 209692637])          # junctions into the long exon
    don_m = on & (js - 1 == DONOR)                                 # junctions out of the long exon
    skip_m = on & (js - 1 == 209680827) & np.isin(je + 1, [209696542, 209700277])
    cry_m = on & (js - 1 == CRYPTIC)
    near_m = on & (np.abs(js - 1 - DONOR) <= 200) & (js - 1 != DONOR)
    res["gtex_junctions_from_cryptic_209696349"] = int(cry_m.sum())
    res["gtex_junctions_from_other_donors_within_200nt"] = [str(x) for x in names[near_m]]
    acc_t, don_t, skip_t = C[acc_m].sum(0), C[don_m].sum(0), C[skip_m].sum(0)
    gl = pd.DataFrame(dict(tissue=tissues, brain=brain, acceptor_side_reads=acc_t, donor_side_reads=don_t, skipping_reads=skip_t,
                           inclusion_acceptor_side=acc_t / np.maximum(acc_t + skip_t, 1),
                           inclusion_donor_side=don_t / np.maximum(don_t + skip_t, 1)))
    gl["inclusion"] = gl.inclusion_acceptor_side
    gl.to_csv(OUT / "gtex_long_exon.tsv", sep="\t", index=False)
    enough = (gl.acceptor_side_reads + gl.skipping_reads) >= 50
    res["gtex_long_exon_inclusion"] = dict(
        junctions_into_exon=[str(x) for x in names[acc_m]], junctions_out_of_exon=[str(x) for x in names[don_m]],
        junctions_skipping=[str(x) for x in names[skip_m]],
        acceptor_side_brain_median=float(gl[gl.brain].inclusion_acceptor_side.median()),
        acceptor_side_other_median=float(gl[~gl.brain & enough].inclusion_acceptor_side.median()),
        donor_side_brain_median=float(gl[gl.brain].inclusion_donor_side.median()),
        donor_side_other_median=float(gl[~gl.brain & enough].inclusion_donor_side.median()),
        acceptor_side_min_brain=float(gl[gl.brain].inclusion_acceptor_side.min()),
        acceptor_side_max_other=float(gl[~gl.brain & enough].inclusion_acceptor_side.max()),
        top10=gl.sort_values("inclusion", ascending=False).head(10)[["tissue", "inclusion_acceptor_side", "inclusion_donor_side"]].to_dict("records"))
    (OUT / "usage.json").write_text(json.dumps(res, indent=1, default=float))

    # ---------- print ----------
    print("MAP2 sites (training labels):")
    for k, d in res["sites"].items():
        gp = d["by_group"]
        fmt = lambda x: "  NA " if x["usage"] is None else f"{x['usage']:.3f} (N {x['N']:.0f})"  # noqa: E731
        print(f"  {k:20s} {d['split']:5s} pooled {d['pooled_usage_training_cell_types']:.3f} alt {d['alternative']!s:5s} ct>=30 {d['cell_types_N30']:3d} ct>=150 {d['cell_types_N150']:3d} | "
              f"NPC {fmt(gp['neural progenitor'])} neuron {fmt(gp['neuron'])} sensory {fmt(gp['sensory neuron'])} other {fmt(gp['other systems'])}")
    print("donor 209696350 by system:")
    for s, v in res["sites"][f"donor {DONOR}"]["by_system"].items():
        print(f"   {s:20s} R {v['R']:7.1f} N {v['N']:7.1f} usage {v['usage'] if v['usage'] is None else round(v['usage'], 3)}")
    print("donor 209696350 per cell type (N >= 30):")
    print(t.sort_values("usage").to_string(index=False))
    print(json.dumps(res.get("donor_209696350_celltype_tests"), indent=1))
    print("read-level long-exon inclusion:", json.dumps(jr, indent=1))
    print("GTEx long-exon inclusion:", json.dumps(res["gtex_long_exon_inclusion"], indent=1))
    print(gl.sort_values("inclusion").to_string(index=False))
    print("GTEx site usage:", json.dumps(gt, indent=1))
    print("GTEx junctions from cryptic donor:", res["gtex_junctions_from_cryptic_209696349"], "others within 200:", res["gtex_junctions_from_other_donors_within_200nt"])


if __name__ == "__main__":
    main()
