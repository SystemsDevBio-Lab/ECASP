#!/usr/bin/env python3
"""Independent re-computation of headline numbers of the MAP2 model-independent ground-truth analysis
(explain_map2_data_*.py). Written from scratch; does not import those scripts.

A. Annotation: exon ending at 209,696,350 in GENCODE v32 (length, frame), CDS position of the donor in MAP2-202.
B. BAM reads: per primary read, intron set (CIGAR N). Inclusion = intron ending at an exon acceptor (209,692,625/637)
   or starting after donor 209,696,350; skipping = intron containing the whole exon. Counts per XF system, Fisher tests,
   donors used within +-200 nt, duplicates of read names, strand ('ts' tag) consistency.
C. Training labels (usage/counts.npz read directly): donor usage per system row, split-half correlation
   (diag/half_counts.npz), Spearman of logit usage with RBP log CPM over training cell types with N >= 30, NOVA1 rank.
   Same for the junction-read labels (usage_reads/) for comparison.
D. GTEx junctions: inclusion of the exon by tissue; also all skipping junctions, not only those from 209,680,827.
E. Sequence: donor 9-mer PWM built from the FASTA directly (both strands), ref / alt scores.
Output: R2/explain/verify/map2_ground_truth.json
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from scipy import stats

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/verify"
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
GTF = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"
FASTA = "/home1/xyf/data/openspliceai_data/fasta/genome.fa"
DON, CRY, V = 209696350, 209696349, 209696351
ACC = (209692625, 209692637)


def logit(r, n, eps=0.02):
    p = np.clip(r / np.maximum(n, 1), eps, 1 - eps)
    return np.log(p / (1 - p))


def part_a(res):
    tx = defaultdict(lambda: {"exons": [], "cds": [], "name": None})
    with open(GTF) as f:
        for line in f:
            if "ENSG00000078018" not in line:
                continue
            p = line.split("\t")
            tid = re.search(r'transcript_id "([^"]+)"', p[8])
            if not tid:
                continue
            t = tx[tid.group(1)]
            nm = re.search(r'transcript_name "([^"]+)"', p[8])
            if nm:
                t["name"] = nm.group(1)
            if p[2] == "exon":
                t["exons"].append((int(p[3]), int(p[4])))
            elif p[2] == "CDS":
                t["cds"].append((int(p[3]), int(p[4])))
    out = {}
    for tid, t in tx.items():
        ex = sorted(t["exons"])
        hit = [e for e in ex if e[1] == DON]
        introns = [(a[1] + 1, b[0] - 1) for a, b in zip(ex[:-1], ex[1:])]
        sk = [i for i in introns if i[0] - 1 < ACC[0] and i[1] + 1 > DON]
        cds = sorted(t["cds"]); cds_len = sum(b - a + 1 for a, b in cds)
        cpos = None
        if hit and cds:
            cpos = sum(min(b, DON) - a + 1 for a, b in cds if a <= DON)
        out[f"{t['name']} {tid}"] = dict(long_exon=hit, length=[b - a + 1 for a, b in hit], skip=sk,
                                         cds_nt=cds_len, aa=(cds_len - 3) // 3 if cds_len else 0, cds_pos_of_donor=cpos)
    res["A_annotation"] = out


def part_b(res):
    bam = pysam.AlignmentFile(BAM)
    rows = []
    names = Counter()
    for r in bam.fetch("chr2", ACC[0] - 5, DON + 5):
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        names[r.query_name] += 1
        pos = r.reference_start  # 0-based
        introns = []
        for op, ln in r.cigartuples:
            if op == 3:
                introns.append((pos + 1, pos + ln))  # 1-based first/last intronic base
            if op in (0, 2, 3, 7, 8):
                pos += ln
        dset = {a - 1 for a, b in introns}
        inc = any(b + 1 in ACC for a, b in introns) or (DON in dset)
        skip = any(a - 1 < ACC[0] and b + 1 > DON for a, b in introns)
        near = sorted(d for d in dset if abs(d - DON) <= 200)
        ts = r.get_tag("ts") if r.has_tag("ts") else ""
        rows.append(dict(name=r.query_name, sys=r.get_tag("XF") if r.has_tag("XF") else "", stage=r.get_tag("XS") if r.has_tag("XS") else "",
                         inc=inc, skip=skip, canon=DON in dset, cry=CRY in dset, near=";".join(map(str, near)),
                         rev=r.is_reverse, ts=ts, cover_donor=r.reference_start + 1 <= DON <= r.reference_end))
    df = pd.DataFrame(rows)
    res["B_reads_overlapping_exon_region"] = len(df)
    res["B_duplicate_read_names"] = int(sum(v > 1 for v in names.values()))
    res["B_inc_and_skip_same_read"] = int((df.inc & df.skip).sum())
    res["B_donors_within_200"] = Counter(x for s in df.near for x in s.split(";") if x)
    res["B_cryptic_reads"] = int(df.cry.sum()); res["B_canonical_reads"] = int(df.canon.sum())
    neural = ["neuron", "neural progenitor", "sensory neuron"]
    df["grp"] = [s if s in neural else "other" for s in df.sys]
    tab = df.groupby("grp")[["inc", "skip"]].sum()
    res["B_inc_skip_by_group"] = tab.astype(int).to_dict("index")
    def fish(a, b):
        t = [[int(tab.loc[a, "inc"]), int(tab.loc[a, "skip"])], [int(tab.loc[b, "inc"]), int(tab.loc[b, "skip"])]]
        o, p = stats.fisher_exact(t); return dict(table=t, OR=o, p=p)
    res["B_fisher_neuron_vs_npc"] = fish("neuron", "neural progenitor")
    res["B_fisher_neuron_vs_other"] = fish("neuron", "other")
    # strand of informative reads relative to the gene (+): ts tag flips the read strand
    inf = df[df.inc | df.skip]
    tx_strand = np.where(inf.ts == "-", ~inf.rev, inf.rev)  # True = transcript on minus
    res["B_informative_reads_transcript_minus_strand"] = int(tx_strand.sum()) if len(inf) else 0
    res["B_informative_ts_tag_values"] = inf.ts.value_counts().to_dict()
    # stratify neuron vs npc by stage (Cochran-Mantel-Haenszel style check: per-stage tables)
    st = {}
    for s, g in df[df.grp.isin(["neuron", "neural progenitor"])].groupby("stage"):
        tt = g.groupby("grp")[["inc", "skip"]].sum()
        st[s] = tt.astype(int).to_dict("index")
    res["B_neuron_npc_by_stage"] = st
    # Mantel-Haenszel pooled OR over stages
    num = den = 0.0
    for s, d in st.items():
        if "neuron" in d and "neural progenitor" in d:
            a, b = d["neuron"]["inc"], d["neuron"]["skip"]; c, e = d["neural progenitor"]["inc"], d["neural progenitor"]["skip"]
            n = a + b + c + e
            if n:
                num += a * e / n; den += b * c / n
    res["B_MH_OR_neuron_vs_npc_stratified_by_stage"] = num / den if den else None
    res["B_reads_covering_donor_by_system"] = df[df.cover_donor].sys.value_counts().to_dict()


def part_c(res):
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct); train = ~ct.held_out.values
    k = int(np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == DON) & (sites.type.values == "donor"))[0][0])
    res["C_site"] = dict(index=k, **{c: str(sites[c].values[k]) for c in ("gene", "strand", "split", "n_using_transcripts")})
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    rbp = list(e["rbp_names"]); E = e["log_cpm"].astype(np.float64)
    assert list(e["conditions"][:n]) == list(ct.cell_type), "condition order != cell_types.tsv"
    for lab in ("usage", "usage_reads"):
        z = np.load(R2 / lab / "counts.npz", allow_pickle=True)
        conds = list(z["conditions"]); R = z["site_reads"][:, k].astype(np.float64); N = z["span_reads"][:, k].astype(np.float64)
        sysu = {c.split(":", 1)[1]: dict(R=R[i], N=N[i], u=R[i] / N[i] if N[i] else None) for i, c in enumerate(conds) if c.startswith("system:")}
        cells = np.nonzero(train & (N[:n] >= 30))[0]
        y = logit(R[cells], N[cells])
        rho = np.array([stats.spearmanr(y, E[cells, j]).correlation for j in range(len(rbp))])
        rho = np.nan_to_num(rho)
        order = np.argsort(-np.abs(rho))
        rk = {g: int(np.nonzero(order == rbp.index(g))[0][0]) + 1 for g in ("NOVA1", "NOVA2")}
        h = np.load(R2 / ("diag" if lab == "usage" else "usage_reads") / "half_counts.npz")
        hr, hn = h["R"][:, :, k].astype(np.float64), h["N"][:, :, k].astype(np.float64)
        okh = train & (hn >= 10).all(1)
        sh = float(np.corrcoef(logit(hr[okh, 0], hn[okh, 0]), logit(hr[okh, 1], hn[okh, 1]))[0, 1]) if okh.sum() > 4 else None
        neu = [c for c in cells if ct.system.values[c] == "neuron"]; npc = [c for c in cells if ct.system.values[c] == "neural progenitor"]
        u = R[:n] / np.maximum(N[:n], 1)
        res[f"C_{lab}"] = dict(
            system_usage={s: v for s, v in sysu.items() if s in ("neuron", "neural progenitor", "sensory neuron")},
            other_systems_pooled=float(sum(v["R"] for s, v in sysu.items() if s not in ("neuron", "neural progenitor", "sensory neuron"))
                                       / max(sum(v["N"] for s, v in sysu.items() if s not in ("neuron", "neural progenitor", "sensory neuron")), 1)),
            n_train_cells_N30=len(cells), n_systems=len(set(ct.system.values[cells])),
            NOVA1_rho=float(rho[rbp.index("NOVA1")]), NOVA2_rho=float(rho[rbp.index("NOVA2")]), ranks=rk,
            top5=[(rbp[j], float(rho[j])) for j in order[:5]],
            split_half=sh, split_half_n=int(okh.sum()),
            neuron_median_u=float(np.median(u[neu])) if neu else None, npc_median_u=float(np.median(u[npc])) if npc else None,
            mw_p=float(stats.mannwhitneyu(u[neu], u[npc]).pvalue) if neu and npc else None)
    # neuron - NPC RBP contrast
    conds = list(e["conditions"]); a = conds.index("system:neuron"); b = conds.index("system:neural progenitor")
    d = E[a] - E[b]; o = np.argsort(-d)
    res["C_neuron_minus_npc"] = dict(NOVA1_rank=int(np.nonzero(o == rbp.index("NOVA1"))[0][0]) + 1, NOVA1=float(d[rbp.index("NOVA1")]),
                                     NOVA2_rank=int(np.nonzero(o == rbp.index("NOVA2"))[0][0]) + 1, n_up_05=int((d > 0.5).sum()),
                                     top12=[(rbp[j], round(float(d[j]), 2)) for j in o[:12]])


def part_d(res):
    j = np.load(R2 / "gtex/junction_by_tissue.npz", allow_pickle=True)
    g = np.load(R2 / "gtex/gtex_counts.npz", allow_pickle=True); tis = list(g["tissues"])
    names = j["names"]; C = j["C"].astype(np.float64)
    sel = np.array([x.startswith("chr2_2096") or x.startswith("chr2_2097") for x in names])
    nm = names[sel]; Cs = C[sel]
    a = np.array([int(x.split("_")[1]) for x in nm]); b = np.array([int(x.split("_")[2]) for x in nm])
    inc = np.isin(b + 1, ACC)
    skip = (a - 1 < ACC[0]) & (b + 1 > DON)
    res["D_skip_junctions_all"] = [str(x) for x in nm[skip]]
    res["D_inc_junctions"] = [str(x) for x in nm[inc]]
    res["D_junctions_from_donors_within_200"] = sorted({int(x) - 1 for x in a if abs(int(x) - 1 - DON) <= 200})
    I, S = Cs[inc].sum(0), Cs[skip].sum(0)
    brain = np.array([t.startswith("Brain") for t in tis])
    frac = I / np.maximum(I + S, 1); enough = (I + S) >= 50
    res["D_brain_median"] = float(np.median(frac[brain])); res["D_other_median"] = float(np.median(frac[~brain & enough]))
    res["D_brain_min"] = float(frac[brain].min()); res["D_other_max"] = float(frac[~brain & enough].max())
    res["D_n_brain"] = int(brain.sum()); res["D_n_other_enough"] = int((~brain & enough).sum())
    # restricted skipping (only from 209,680,827), as in the analysis
    sk2 = skip & (a - 1 == 209680827)
    S2 = Cs[sk2].sum(0); f2 = I / np.maximum(I + S2, 1)
    res["D_brain_median_skip_from_209680827_only"] = float(np.median(f2[brain]))
    res["D_other_median_skip_from_209680827_only"] = float(np.median(f2[~brain & ((I + S2) >= 50)]))


def part_e(res):
    fa = pysam.FastaFile(FASTA)
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    d = sites[sites.type == "donor"]
    comp = str.maketrans("ACGTN", "TGCAN")
    seqs = []
    for c, p, s in zip(d.chrom.values, d.pos.values, d.strand.values):
        if s == "+":
            q = fa.fetch(c, p - 3, p + 6).upper()       # p-2 .. p+6
        else:
            q = fa.fetch(c, p - 7, p + 2).upper().translate(comp)[::-1]  # p+2 .. p-6 reversed
        seqs.append(q)
    seqs = np.array(seqs)
    gt = np.mean([q[3:5] == "GT" for q in seqs])
    ok = np.array([len(q) == 9 and set(q) <= set("ACGT") for q in seqs])
    M = np.array([[ "ACGT".index(ch) for ch in q] for q in seqs[ok]])
    cnt = np.stack([(M == bb).sum(0) for bb in range(4)], 1) + 1.0
    pwm = np.log2(cnt / cnt.sum(1, keepdims=True) / 0.25)
    allsc = pwm[np.arange(9)[None], M].sum(1)
    sc = lambda q: float(sum(pwm[i, "ACGT".index(ch)] for i, ch in enumerate(q)))  # noqa: E731
    ref = fa.fetch("chr2", V - 21, V + 20).upper()  # V-20..V+20, variant at index 20
    assert ref[20] == "G"
    alt = ref[:20] + "T" + ref[21:]
    def nine(s, p):
        i = p - (V - 20); return s[i - 2:i + 7]
    out = {}
    for p in (DON, CRY, DON + 2):
        r9, a9 = nine(ref, p), nine(alt, p)
        out[str(p)] = dict(ref=r9, alt=a9, ref_score=sc(r9), alt_score=sc(a9),
                           ref_pct=float((allsc < sc(r9)).mean()), alt_pct=float((allsc < sc(a9)).mean()))
    res["E_fraction_donors_GT"] = float(gt); res["E_n_donors"] = int(ok.sum()); res["E_scores"] = out
    res["E_context"] = ref[:20] + "|" + ref[20:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for f in (part_a, part_c, part_d, part_e, part_b):
        f(res)
        print(f.__name__, "done", flush=True)
    (OUT / "map2_ground_truth.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
