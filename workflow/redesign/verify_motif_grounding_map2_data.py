#!/usr/bin/env python3
"""Verifier (independent of explain_motif_*): MAP2 sequence, coordinates, YCAY positions, observed usage vs NOVA1.
Reads the genome through the .fai index directly (no round2_trunk.Genome)."""
import json, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, R2

FA = "/home1/xyf/data/openspliceai_data/fasta/genome.fa"
def fetch(chrom, start, end):  # 1-based inclusive
    for l in open(FA + ".fai"):
        n, ln, off, lb, lby = l.split("\t")[:5]
        if n == chrom:
            ln, off, lb, lby = int(ln), int(off), int(lb), int(lby); break
    out = []
    with open(FA, "rb") as f:
        for p in range(start, end + 1):
            pass
        s0 = start - 1; e0 = end
        a = off + (s0 // lb) * lby + s0 % lb; b = off + ((e0 - 1) // lb) * lby + (e0 - 1) % lb
        f.seek(a); raw = f.read(b - a + 1).decode().replace("\n", "")
    return raw.upper()

out = {}
VPOS, DON, CRY = 209696351, 209696350, 209696349
s = fetch("chr2", DON - 400, DON + 400)
out["ref_base_at_variant"] = s[VPOS - (DON - 400)]
out["canonical_-10_+12"] = s[390:400 + 1] + "|" + s[401:413]
ycay = [m.start() - 400 for m in re.finditer(r"(?=[CT]CA[CT])", s)]
out["ycay_positions_rel_canonical"] = ycay
sites, ct, R, N, Rc, Nc, F, X, sys_idx, n_sys = load()
m2 = sites[(sites.chrom == "chr2") & (sites.pos.between(DON - 2000, DON + 2000))]
out["sites_near"] = m2[["gene", "chrom", "strand", "type", "pos", "split", "n_using_transcripts"]].astype(str).values.tolist()
row = int(np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == DON))[0][0])
out["row"] = row; out["strand"] = sites.strand.values[row]; out["type"] = sites.type.values[row]
out["cryptic_in_table"] = bool(((sites.chrom.values == "chr2") & (sites.pos.values == CRY)).any())
tr = ~ct.held_out.values
r, n = R[row].astype(float), N[row].astype(float)
out["pooled_usage_train"] = float(r[tr].sum() / n[tr].sum())
out["pooled_usage_all"] = float(r.sum() / n.sum())
out["n_train_ct_ge30"] = int((tr & (n >= 30)).sum()); out["n_train_ct_ge150"] = int((tr & (n >= 150)).sum())
e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
names = list(e["rbp_names"]); z = e["z"][:145]; conds = list(e["conditions"])
assert conds[:145] == list(ct.cell_type.values), "condition order mismatch"
zn = z[:, names.index("NOVA1")]
ok = tr & (n >= 30)
u = np.clip(r / np.maximum(n, 1), 0.02, 0.98); L = np.log(u / (1 - u))
out["pearson_logit_vs_nova1_z_ge30"] = [float(x) for x in pearsonr(L[ok], zn[ok])]
out["spearman_logit_vs_nova1_z_ge30"] = float(spearmanr(L[ok], zn[ok])[0])
# also raw usage, reads-weighted, and >=150
uu = r / np.maximum(n, 1)
out["pearson_rawusage_vs_nova1_z_ge30"] = [float(x) for x in pearsonr(uu[ok], zn[ok])]
ok2 = tr & (n >= 150)
out["usage_ge150_by_ct"] = [(ct.cell_type.values[i], ct.system.values[i], int(r[i]), int(n[i]), float(zn[i])) for i in np.nonzero(ok2)[0]]
# neuron vs non-neuron pooled usage (all training)
neu = tr & (ct.system.values == "neuron")
out["pooled_usage_neuron_train"] = float(r[neu].sum() / n[neu].sum()); out["pooled_usage_nonneuron_train"] = float(r[tr & ~neu].sum() / n[tr & ~neu].sum())
out["n_neuron_train_ct"] = int(neu.sum()); out["nova1_ct_z_neuron_train"] = zn[neu].round(2).tolist()
out["nova1_z_system_neuron"] = float(e["z"][conds.index("system:neuron"), names.index("NOVA1")])
# binomial-weighted logistic check: weighted corr of usage with NOVA1 z over all training cts with >=1 read
w = n[tr]; ok3 = w > 0
out["read_weighted_corr_usage_vs_nova1_z"] = float(np.cov(uu[tr][ok3], zn[tr][ok3], aweights=w[ok3])[0, 1] /
                                                np.sqrt(np.cov(uu[tr][ok3], aweights=w[ok3]) * np.cov(zn[tr][ok3], aweights=w[ok3])))
# X_cond check: system block + ct-minus-system block = ct z
nr = len(names)
out["xcond_sum_equals_ct_z_maxdiff"] = float(np.abs(X[:, :nr] + X[:, nr:] - z).max())
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(R2 / "explain/verify/verify_motif_grounding_map2_data.json", "w"), indent=1, default=str)
