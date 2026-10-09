#!/usr/bin/env python3
"""Third check: donor-side-only inclusion (canonical-donor junction reads vs skipping reads), neuron vs neural progenitor,
stratified by stage and by embryo (CMH); genomic sequence where the acceptor-only reads end (internal priming?).
Output: R2/explain/verify/map2_ground_truth3.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd, pysam
from scipy import stats
OUT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2/explain/verify")
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
DON, ACC = 209696350, (209692625, 209692637)
def cmh(tabs):
    num = den = sa = se = sv = 0.0
    for (a, b), (c, d) in tabs:
        n = a + b + c + d
        if n < 2: continue
        num += a * d / n; den += b * c / n; r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        sa += a; se += r1 * c1 / n; sv += r1 * r2 * c1 * c2 / (n * n * (n - 1))
    chi = (abs(sa - se) - 0.5) ** 2 / sv
    return dict(MH_OR=num / den if den else None, p=float(stats.chi2.sf(chi, 1)))
rows = []
for r in pysam.AlignmentFile(BAM).fetch("chr2", ACC[0] - 5, DON + 5):
    if r.is_secondary or r.is_supplementary or r.is_unmapped: continue
    pos = r.reference_start; intr = []
    for op, ln in r.cigartuples:
        if op == 3: intr.append((pos + 1, pos + ln))
        if op in (0, 2, 3, 7, 8): pos += ln
    rows.append(dict(sys=r.get_tag("XF"), emb=r.get_tag("XE"), stage=r.get_tag("XS"), canon=any(a - 1 == DON for a, b in intr),
                     skip=any(a - 1 < ACC[0] and b + 1 > DON for a, b in intr), acc=any(b + 1 in ACC for a, b in intr), end=r.reference_end,
                     rev=r.is_reverse))
df = pd.DataFrame(rows); d = df[df.sys.isin(["neuron", "neural progenitor"]) & (df.canon | df.skip)]
res = {}
for s in ("stage", "emb"):
    tabs = []
    for k, g in d.groupby(s):
        n_, p_ = g[g.sys == "neuron"], g[g.sys == "neural progenitor"]
        tabs.append([[int(n_.canon.sum()), int(n_.skip.sum())], [int(p_.canon.sum()), int(p_.skip.sum())]])
    res[f"donor_side_cmh_by_{s}"] = dict(cmh(tabs), tables=tabs)
fa = pysam.FastaFile("/home1/xyf/data/openspliceai_data/fasta/genome.fa")
ao = df[df.acc & ~df.canon]
res["acc_only_end_counts"] = ao.end.value_counts().head(5).to_dict()
res["acc_only_read_reverse_flag"] = ao.rev.value_counts().to_dict()
e = int(ao.end.mode()[0])
res["seq_mode_end_minus20_plus30"] = fa.fetch("chr2", e - 20, e) .upper() + "|" + fa.fetch("chr2", e, e + 30).upper()
(OUT / "map2_ground_truth3.json").write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res, indent=1, default=str))
