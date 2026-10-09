#!/usr/bin/env python3
"""Verifier (independent of explain_encode_map2_observed.py and explain_map2_data_*.py): read-level evidence at the
MAP2 long exon (chr2:209,692,625/637-209,696,350, + strand) in the merged embryo long-read BAM.

Per primary alignment overlapping the exon (introns = CIGAR N, 1-based intronic bases):
  donor use      intron starting at 209,696,351 (canonical donor 209,696,350 used)
  cryptic use    intron starting at 209,696,350 (cryptic donor 209,696,349 used)
  acceptor use   intron ending at 209,692,624 or 209,692,636 (splices into the long exon)
  skip           intron that starts <= 209,692,624 and ends >= 209,696,351 (spans the whole exon)
Counts per developmental system (XF tag), raw reads and UMI-deduplicated (barcode_UMI + sample TS).
Also compares with the transcript-based label N/R at the donor (counts.npz) per system.
Output: R2/explain/verify/verify_encode_knockdown_map2_reads.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pysam
from scipy.stats import fisher_exact

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
EX_A = (209692625, 209692637); EX_D = 209696350


def main():
    bam = pysam.AlignmentFile(BAM)
    cnt = defaultdict(lambda: defaultdict(int)); umis = defaultdict(lambda: defaultdict(set))
    seen = set()
    for r in bam.fetch("chr2", EX_A[0] - 1, EX_D + 1):
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        if r.query_name in seen:
            continue
        seen.add(r.query_name)
        p = r.reference_start; introns = []
        for op, ln in r.cigartuples:
            if op == 3:
                introns.append((p + 1, p + ln))
            if op in (0, 2, 3, 7, 8):
                p += ln
        don = any(a == EX_D + 1 for a, b in introns)
        cry = any(a == EX_D for a, b in introns)
        acc = any(b in (EX_A[0] - 1, EX_A[1] - 1) for a, b in introns)
        skip = any(a <= EX_A[0] - 1 and b >= EX_D + 1 for a, b in introns)
        sysn = r.get_tag("XF") if r.has_tag("XF") else "NA"
        umi = (r.get_tag("TS") if r.has_tag("TS") else "", r.query_name.split("#")[0])
        for k, v in (("donor", don), ("cryptic", cry), ("acceptor", acc), ("skip", skip), ("inclusion", don or acc),
                     ("any_read", True)):
            if v:
                cnt[sysn][k] += 1; umis[sysn][k].add(umi)
    res = {"raw": {s: dict(v) for s, v in cnt.items()}, "umi": {s: {k: len(x) for k, x in v.items()} for s, v in umis.items()}}

    def summarize(tab):
        out = {}
        groups = {"neuron": ["neuron"], "neural progenitor": ["neural progenitor"], "sensory neuron": ["sensory neuron"]}
        others = [s for s in tab if s not in ("neuron", "neural progenitor", "sensory neuron", "NA")]
        groups["other systems"] = others; groups["all"] = list(tab)
        for g, ss in groups.items():
            inc = sum(tab[s].get("inclusion", 0) for s in ss); sk = sum(tab[s].get("skip", 0) for s in ss)
            dn = sum(tab[s].get("donor", 0) for s in ss)
            out[g] = dict(inclusion_reads=inc, skip_reads=sk, inclusion=inc / max(inc + sk, 1), donor_reads=dn,
                          donor_side_usage=dn / max(dn + sk, 1), cryptic_reads=sum(tab[s].get("cryptic", 0) for s in ss))
        def fis(a, b):
            t = [[out[a]["inclusion_reads"], out[a]["skip_reads"]], [out[b]["inclusion_reads"], out[b]["skip_reads"]]]
            o, p = fisher_exact(t); return dict(table=t, odds_ratio=float(o), p=float(p))
        def fis_d(a, b):
            t = [[out[a]["donor_reads"], out[a]["skip_reads"]], [out[b]["donor_reads"], out[b]["skip_reads"]]]
            o, p = fisher_exact(t); return dict(table=t, odds_ratio=float(o), p=float(p))
        out["fisher_inclusion_neuron_vs_neural_progenitor"] = fis("neuron", "neural progenitor")
        out["fisher_inclusion_neuron_vs_other_systems"] = fis("neuron", "other systems")
        out["fisher_donor_side_neuron_vs_neural_progenitor"] = fis_d("neuron", "neural progenitor")
        # neuron vs all non-neuron reads
        rest = [s for s in tab if s not in ("neuron", "NA")]
        inc_r = sum(tab[s].get("inclusion", 0) for s in rest); sk_r = sum(tab[s].get("skip", 0) for s in rest)
        o, p = fisher_exact([[out["neuron"]["inclusion_reads"], out["neuron"]["skip_reads"]], [inc_r, sk_r]])
        out["fisher_inclusion_neuron_vs_all_rest"] = dict(table=[[out["neuron"]["inclusion_reads"], out["neuron"]["skip_reads"]], [inc_r, sk_r]],
                                                          odds_ratio=float(o), p=float(p))
        return out
    res["summary_raw"] = summarize(res["raw"]); res["summary_umi"] = summarize(res["umi"])

    # transcript-based label at the donor, per system (rows 145.. of counts.npz)
    import pandas as pd
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True); conds = list(z["conditions"])
    k = int(np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == EX_D) & (sites.type.values == "donor"))[0][0])
    Rl, Nl = z["site_reads"][:, k].astype(float), z["span_reads"][:, k].astype(float)
    res["label_by_system"] = {c.split(":", 1)[1]: dict(R=Rl[i], N=Nl[i]) for i, c in enumerate(conds) if c.startswith("system:")}
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    res["label_pooled_145"] = dict(R=float(Rl[:n].sum()), N=float(Nl[:n].sum()), usage=float(Rl[:n].sum() / Nl[:n].sum()))
    neu = ct.system.values == "neuron"
    t = [[Rl[:n][neu].sum(), Nl[:n][neu].sum() - Rl[:n][neu].sum()], [Rl[:n][~neu].sum(), Nl[:n][~neu].sum() - Rl[:n][~neu].sum()]]
    o, p = fisher_exact(t); res["label_fisher_neuron_vs_rest"] = dict(table=t, odds_ratio=float(o), p=float(p))
    out = R2 / "explain/verify/verify_encode_knockdown_map2_reads.json"
    out.write_text(json.dumps(res, indent=1, default=float)); print(json.dumps({k: res[k] for k in res if k not in ("raw", "umi")}, indent=1, default=float))


if __name__ == "__main__":
    main()
