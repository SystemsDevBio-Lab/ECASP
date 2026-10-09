#!/usr/bin/env python3
"""MAP2 variant chr2:209,696,351 G>T, model-independent ground truth, part 4: sequence.

1. Reference and alternative sequence +-200 nt around the variant (same genome FASTA as round2_trunk.Genome; MAP2 is
   on the + strand, so genomic = transcript orientation). The variant is the +1 G of the intron after the long exon.
2. Splice-site strength without any model: a position weight matrix of the 9-mer (-3..+6) built from all donor sites
   of the round-2 site table (site_seq_400.npy), log-odds against uniform; scores of the canonical donor 209,696,350,
   the cryptic donor 209,696,349 (gained by the round-1 model), and the other candidate donors within +-10 nt, on the
   reference and alternative allele, with their percentile among all donors.
3. RBP motifs: every PWM of the catalog (rbp_motifs.meme), scanned on the transcript strand with the conventions of
   round2_motifs.py (log-odds against the catalog background, PWMs with a homopolymer consensus dropped, hit = score
   >= 85% of the way from the PWM's minimum to its maximum). For every PWM placement that covers the variant: reference
   and alternative score; hits created or destroyed by the variant; largest relative score changes.
4. NOVA YCAY (Y = C/T): count in +-100 and +-200 nt around the donor (and exon side / intron side separately) versus the
   distribution over all donor sites (site_seq_400.npy), and over alternative donors only; YCAY created or destroyed by
   the variant. Same for the hit density of the catalog NOVA1/NOVA2 PWMs.
Output: R2/explain/map2_data/seq.json, motif_changes.tsv
Usage: python explain_map2_data_seq.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_motifs import read_meme, CAT, REL  # noqa: E402
from round2_train import R2, EPS  # noqa: E402

OUT = R2 / "explain/map2_data"
FASTA = "/home1/xyf/data/openspliceai_data/fasta/genome.fa"
CHROM, VPOS, REF, ALT, DONOR, CRYPTIC = "chr2", 209696351, "G", "T", 209696350, 209696349
W = 200
ENC = {c: i for i, c in enumerate("ACGT")}


def ycay_starts(s):
    return [k for k in range(len(s) - 3) if s[k] in "CT" and s[k + 1:k + 3] == "CA" and s[k + 3] in "CT"]


def count_ycay_codes(Q, a, b):
    """YCAY 4-mers lying fully within window columns [a, b) of uint8 codes Q [n, L] (0-3 = ACGT)"""
    y1 = (Q[:, a:b - 3] == 1) | (Q[:, a:b - 3] == 3)
    c = Q[:, a + 1:b - 2] == 1; aa = Q[:, a + 2:b - 1] == 0
    y2 = (Q[:, a + 3:b] == 1) | (Q[:, a + 3:b] == 3)
    return (y1 & c & aa & y2).sum(1)


def main():
    fa = pysam.FastaFile(FASTA)
    ref = fa.fetch(CHROM, VPOS - 1 - W, VPOS + W).upper()  # positions VPOS-W .. VPOS+W
    assert ref[W] == REF, ref[W]
    alt = ref[:W] + ALT + ref[W + 1:]
    pos = np.arange(VPOS - W, VPOS + W + 1)
    res = dict(variant=f"{CHROM}:{VPOS} {REF}>{ALT}", ref_window=ref, alt_window=alt,
               context_ref=ref[W - 15:W] + "|" + ref[W:W + 15], context_alt=alt[W - 15:W] + "|" + alt[W:W + 15],
               note="'|' separates the last exonic base 209,696,350 from the intronic +1 base 209,696,351")

    # ---------- donor PWM from all donor sites ----------
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    Q = np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")
    dmask = (sites.type.values == "donor")
    dQ = np.asarray(Q[dmask])  # [n donors, 801], site (last exonic base) at column 400
    nine = dQ[:, 400 - 2:400 + 7]  # -3..+6 relative to the exon/intron boundary: exon -3,-2,-1 = cols 398,399,400
    ok = (nine < 4).all(1)
    cnt = np.stack([(nine[ok] == b).sum(0) for b in range(4)], 1) + 1.0  # [9, 4]
    pwm = np.log2(cnt / cnt.sum(1, keepdims=True) / 0.25)
    score = lambda s9: float(sum(pwm[k, ENC[c]] for k, c in enumerate(s9)) if all(c in ENC for c in s9) else np.nan)  # noqa: E731
    all_scores = (pwm[np.arange(9)[None, :], nine[ok]]).sum(1)
    def donor9(seq, p):  # p = last exonic base (genomic), window -3..+6 = p-2 .. p+6
        i = p - (VPOS - W)
        return seq[i - 2:i + 7]
    don = {}
    for p in range(DONOR - 10, DONOR + 11):
        s_r, s_a = donor9(ref, p), donor9(alt, p)
        if s_r[3:5] == "GT" or s_a[3:5] == "GT" or p in (DONOR, CRYPTIC):
            sr, sa = score(s_r), score(s_a)
            don[str(p)] = dict(ref_9mer=s_r[:3] + "|" + s_r[3:], alt_9mer=s_a[:3] + "|" + s_a[3:], ref_score=sr, alt_score=sa,
                               ref_percentile_among_donors=float((all_scores < sr).mean()), alt_percentile_among_donors=float((all_scores < sa).mean()))
    res["donor_pwm_scores"] = don
    res["donor_pwm_n_sites"] = int(ok.sum())

    # ---------- catalog PWMs ----------
    bg = json.load(open(CAT / "background.json")); bgv = np.array([bg["probabilities"][b] for b in "ACGT"])
    pwms = read_meme(CAT / "rbp_motifs.meme")
    mc = pd.read_csv(CAT / "motif_catalog.tsv", sep="\t")
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); cond_rbps = set(e["rbp_names"])
    rows = []
    r_codes = np.array([ENC.get(c, 4) for c in ref]); a_codes = np.array([ENC.get(c, 4) for c in alt])
    n_scanned = 0
    for _, m in mc.iterrows():
        if len(set(str(m.argmax_ppm_sequence_audit_only))) <= 1:
            continue
        P = np.clip(pwms[m.canonical_pwm_id], 1e-4, 1); lod = np.log(P / bgv[None]); w = len(lod)
        lo, hi = lod.min(1).sum(), lod.max(1).sum(); thr = lo + REL * (hi - lo)
        names = json.loads(m.factor_gene_names); n_scanned += 1
        for st in range(W - w + 1, W + 1):  # placements covering the variant (index W)
            rs = sum(lod[k, r_codes[st + k]] for k in range(w)); as_ = sum(lod[k, a_codes[st + k]] for k in range(w))
            rel_r, rel_a = (rs - lo) / (hi - lo), (as_ - lo) / (hi - lo)
            if max(rel_r, rel_a) < 0.7:
                continue
            rows.append(dict(pwm=m.canonical_pwm_id, rbps=",".join(names), in_condition_rbps=any(n in cond_rbps for n in names),
                             start=int(pos[st]), ref_kmer=ref[st:st + w], alt_kmer=alt[st:st + w],
                             ref_rel=float(rel_r), alt_rel=float(rel_a), delta_rel=float(rel_a - rel_r),
                             ref_hit=bool(rs >= thr), alt_hit=bool(as_ >= thr)))
    mt = pd.DataFrame(rows)
    mt.to_csv(OUT / "motif_changes.tsv", sep="\t", index=False)
    created = mt[mt.alt_hit & ~mt.ref_hit]; destroyed = mt[mt.ref_hit & ~mt.alt_hit]
    agg = lambda d: d.groupby("rbps").agg(n=("pwm", "size"), best_delta=("delta_rel", lambda x: float(x.abs().max())),  # noqa: E731
                                           kmers=("ref_kmer", lambda x: ",".join(sorted(set(x))[:4]))).reset_index().sort_values("best_delta", ascending=False)
    res["pwms_scanned"] = n_scanned
    res["motif_hits_created"] = agg(created).to_dict("records") if len(created) else []
    res["motif_hits_destroyed"] = agg(destroyed).to_dict("records") if len(destroyed) else []
    res["nova_pwm_placements_over_variant"] = mt[mt.rbps.str.contains("NOVA")].sort_values("delta_rel").to_dict("records")

    # ---------- NOVA YCAY ----------
    ry = ycay_starts(ref); ay = ycay_starts(alt)
    res["ycay_destroyed_by_variant"] = [int(pos[k]) for k in set(ry) - set(ay)]
    res["ycay_created_by_variant"] = [int(pos[k]) for k in set(ay) - set(ry)]
    # windows relative to the donor (last exonic base at column 400 of site_seq_400)
    windows = {"+-100": (300, 501), "+-200": (200, 601), "exon side -200..0": (200, 401), "intron side +1..+200": (401, 601),
               "intron side +1..+100": (401, 501)}
    pooled = None
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    n_ct = len(pd.read_csv(R2 / "cell_types.tsv", sep="\t"))
    Rs, Ns = z["site_reads"][:n_ct].sum(0), z["span_reads"][:n_ct].sum(0)
    pooled = Rs / np.maximum(Ns, 1)
    alt_donor = (pooled[dmask] >= EPS) & (pooled[dmask] <= 1 - EPS)
    k_map2 = int(np.nonzero(dmask & (sites.chrom.values == CHROM) & (sites.pos.values == DONOR))[0][0])
    k_in_d = int(np.nonzero(np.nonzero(dmask)[0] == k_map2)[0][0])
    seq_map2 = "".join("ACGTN"[c] for c in dQ[k_in_d])  # checked against the FASTA window below
    yc = {}
    for nm, (a, b) in windows.items():
        c_all = count_ycay_codes(dQ, a, b); v = int(c_all[k_in_d])
        yc[nm] = dict(map2_donor=v, all_donors_mean=float(c_all.mean()), all_donors_percentile=float((c_all < v).mean() + 0.5 * (c_all == v).mean()),
                      alternative_donors_mean=float(c_all[alt_donor].mean()),
                      alternative_donors_percentile=float((c_all[alt_donor] < v).mean() + 0.5 * (c_all[alt_donor] == v).mean()))
        # alt allele count from the FASTA window (donor at index W-1 of ref/alt)
        i0 = W - 1 + (a - 400); i1 = W - 1 + (b - 400)
        if 0 <= i0 and i1 <= len(alt):
            yc[nm]["map2_donor_alt_allele"] = len(ycay_starts(alt[i0:i1]))
            yc[nm]["map2_donor_ref_from_fasta"] = len(ycay_starts(ref[i0:i1]))
    res["ycay"] = yc
    res["n_donors"] = int(dmask.sum()); res["n_alternative_donors"] = int(alt_donor.sum())
    res["site_seq_matches_fasta"] = seq_map2[400 - 199:400 + 202] == ref[:401]
    # NOVA PWM hit density from motif_profiles (round2_motifs.py), MAP2 donor vs all donors
    mp = np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r"); mr = (R2 / "embed/motif_rbps.txt").read_text().split()
    regions = ["[-400,-101]", "[-100,-21]", "[-20,+20]", "[+21,+100]", "[+101,+400]"]
    dens = {}
    for g in ("NOVA1", "NOVA2"):
        if g in mr:
            j = mr.index(g); D = np.asarray(mp[dmask][:, j, :], np.float32); v = D[k_in_d]
            dens[g] = {r: dict(map2=float(v[q]), all_donors_mean=float(D[:, q].mean()), percentile=float((D[:, q] < v[q]).mean() + 0.5 * (D[:, q] == v[q]).mean()))
                       for q, r in enumerate(regions)}
    res["nova_pwm_hit_density"] = dens
    (OUT / "seq.json").write_text(json.dumps(res, indent=1, default=float))

    print("context ref:", res["context_ref"]); print("context alt:", res["context_alt"])
    print("site_seq_400 window matches FASTA:", res["site_seq_matches_fasta"])
    print(f"donor PWM ({res['donor_pwm_n_sites']} donors):")
    for p, v in don.items():
        print(f"   {p}: ref {v['ref_9mer']} {v['ref_score']:6.2f} (pct {v['ref_percentile_among_donors']:.3f})   alt {v['alt_9mer']} {v['alt_score']:6.2f} (pct {v['alt_percentile_among_donors']:.3f})")
    print("PWMs scanned:", n_scanned)
    print("motif hits created:"); print(pd.DataFrame(res["motif_hits_created"]).to_string(index=False) if res["motif_hits_created"] else "   none")
    print("motif hits destroyed:"); print(pd.DataFrame(res["motif_hits_destroyed"]).to_string(index=False) if res["motif_hits_destroyed"] else "   none")
    print("NOVA PWM placements over the variant (rel score >= 0.7 on either allele):")
    for r in res["nova_pwm_placements_over_variant"]:
        print(f"   {r['pwm']} {r['rbps']:20s} {r['ref_kmer']}->{r['alt_kmer']} rel {r['ref_rel']:.2f}->{r['alt_rel']:.2f} hit {r['ref_hit']}->{r['alt_hit']}")
    print("YCAY destroyed:", res["ycay_destroyed_by_variant"], "created:", res["ycay_created_by_variant"])
    print(json.dumps(yc, indent=1))
    print(json.dumps(dens, indent=1))


if __name__ == "__main__":
    main()
