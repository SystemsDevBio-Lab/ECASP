#!/usr/bin/env python3
"""MAP2 variant chr2:209,696,351 G>T, model-independent ground truth, part 1: locus structure and read-level evidence.

1. Annotation. The exon that ends at the canonical donor 209,696,350 (last exonic base; the variant is the intronic +1
   G). For every MAP2 transcript in GENCODE v32 (names from the GENCODE v32 GTF), in the treatment annotation
   (GENCODE + confident long-read transcripts) and the control annotation (GENCODE only), and among all long-read
   transcript models: does it include this exon, skip it (an intron spanning it), or end inside it; exon length and
   frame; coding length; which donors within +-200 nt of 209,696,350 any transcript uses (in particular the cryptic
   donor 209,696,349 the round-1 model gains with the alternative allele).
2. Reads. Every primary long read over the MAP2 locus in the merged embryo long-read BAM (per-read system tag XF,
   cell-type tag XT, assigned transcript TX). Per read: which donor it splices from near the variant, whether it skips
   the long exon (and to which acceptor), whether it splices into the long exon's acceptor, whether it runs through
   the donor unspliced. Tallies per developmental system and per neuron cell type; inclusion of the long exon per
   system = reads with evidence of the exon / (those + reads skipping it).
Output: R2/explain/map2_data/locus.json, read_classes.tsv (one row per read), donor_jitter.tsv
Usage: python explain_map2_data_locus.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
OUT = BASE / "round2/explain/map2_data"
GENCODE_GTF = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"   # GENCODE v32 with transcript names
LR_GTF = "/home2/xyf/project/OpenSpliceAI/Final_data/20260110_OUT.transcript_models_reid.sorted.gtf"
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
GENE, CHROM = "ENSG00000078018", "chr2"
GENE_START, GENE_END = 209423965, 209734118
VPOS, DONOR, CRYPTIC = 209696351, 209696350, 209696349
EXON_STARTS = (209692625, 209692637)   # alternative acceptors of the long exon (first exonic base)
NEAR = 200


def gtf_transcripts(path, gene_filter, feature_mrna=False):
    """{transcript: dict(exons=[(a,b)], cds=int, name=str, type=str, source=str)} for one gene (+ strand)"""
    tx = defaultdict(lambda: dict(exons=[], cds=0, name="", type="", source=""))
    pat_t = re.compile(r'transcript_id[ =]"?([^";]+)"?')
    with open(path) as f:
        for line in f:
            if gene_filter not in line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if p[0] != CHROM:
                continue
            a = p[8]
            if p[2] == "exon":
                m = re.search(r'Parent=([^;]+)', a) if feature_mrna else pat_t.search(a)
                if m:
                    tx[m.group(1)]["exons"].append((int(p[3]), int(p[4])))
            elif p[2] == "CDS" and not feature_mrna:
                tx[pat_t.search(a).group(1)]["cds"] += int(p[4]) - int(p[3]) + 1
            elif p[2] in ("transcript", "mRNA"):
                m = re.search(r'ID=([^;]+)', a) if feature_mrna else pat_t.search(a)
                t = m.group(1)
                nm = re.search(r'transcript_name "([^"]+)"', a); ty = re.search(r'transcript_type "([^"]+)"', a)
                src = re.search(r'transcript_source=([^;]+)', a)
                tx[t]["name"] = nm.group(1) if nm else t
                tx[t]["type"] = ty.group(1) if ty else ""
                tx[t]["source"] = src.group(1) if src else p[1]
    return dict(tx)


def gene_tx_ids(path, gene):
    ids = set()
    with open(path) as f:
        for line in f:
            if gene in line and ("\ttranscript\t" in line or "\tmRNA\t" in line):
                m = re.search(r'transcript_id[ =]"?([^";]+)"?', line)
                ids.add(m.group(1))
    return ids


def classify(exons):
    e = sorted(exons)
    introns = [(b + 1, a2 - 1) for (_, b), (a2, _) in zip(e[:-1], e[1:])]
    long_exon = [(a, b) for a, b in e if b == DONOR and a <= EXON_STARTS[1]]
    near_donors = sorted({s - 1 for s, _ in introns if abs(s - 1 - DONOR) <= NEAR})
    skip = [(s - 1, t + 1) for s, t in introns if s - 1 < EXON_STARTS[0] and t + 1 > DONOR]
    inside_end = [(a, b) for a, b in e if a <= DONOR and b >= EXON_STARTS[0] and b != DONOR]
    if long_exon:
        status = "includes long exon (uses donor 209,696,350)"
    elif skip:
        status = f"skips long exon (intron {skip[0][0]}->{skip[0][1]})"
    elif inside_end:
        status = "exon overlapping the long exon without using its donor"
    elif e[-1][1] < EXON_STARTS[0] or e[0][0] > DONOR:
        status = "does not reach the long exon"
    else:
        status = "other"
    return dict(status=status, long_exon=[list(x) for x in long_exon], donors_within_200nt=near_donors,
                uses_cryptic_209696349=CRYPTIC in near_donors, skip_junctions=[list(x) for x in skip])


def read_introns(r):
    """introns as (first intronic base, last intronic base), 1-based; and aligned blocks (1-based inclusive)"""
    pos = r.reference_start + 1; introns, blocks = [], []
    for op, ln in r.cigartuples:
        if op in (0, 2, 7, 8):
            blocks.append((pos, pos + ln - 1)); pos += ln
        elif op == 3:
            introns.append((pos, pos + ln - 1)); pos += ln
    return introns, blocks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    # ---------------- 1. annotation ----------------
    gc = gtf_transcripts(GENCODE_GTF, GENE)
    gencode = []
    for t, d in sorted(gc.items(), key=lambda kv: kv[1]["name"]):
        c = classify(d["exons"])
        gencode.append(dict(transcript=t, name=d["name"], biotype=d["type"], cds_nt=d["cds"],
                            protein_aa=(d["cds"] // 3 - 1) if d["cds"] else 0, n_exons=len(d["exons"]),
                            span=[min(a for a, _ in d["exons"]), max(b for _, b in d["exons"])], **c))
    res["gencode_v32"] = gencode
    for tag, path in (("treatment_gff3", BASE / "annotation/treatment.gff3"), ("control_gff3", BASE / "annotation/control.gff3")):
        ids = gene_tx_ids(path, GENE)
        # parse exons of these transcripts (gff3: exon Parent=<transcript>)
        ex = defaultdict(list); src = {}
        with open(path) as f:
            for line in f:
                if not line.startswith(CHROM + "\t"):
                    continue
                p = line.split("\t")
                if p[2] == "exon":
                    m = re.search(r'Parent=([^;\n]+)', p[8])
                    if m and m.group(1) in ids:
                        ex[m.group(1)].append((int(p[3]), int(p[4])))
                elif p[2] == "mRNA":
                    m = re.search(r'ID=([^;\n]+)', p[8])
                    if m and m.group(1) in ids:
                        src[m.group(1)] = p[1]
        res[tag] = [dict(transcript=t, source=src.get(t, ""), name=gc[t]["name"] if t in gc else "", n_exons=len(ex[t]),
                         **classify(ex[t])) for t in sorted(ex)]
    # all long-read transcript models of the locus (kept or not)
    lr = defaultdict(list); lr_gene = {}
    pat_t = re.compile(r'transcript_id "([^"]+)"'); pat_g = re.compile(r'gene_id "([^"]+)"')
    with open(LR_GTF) as f:
        for line in f:
            if not line.startswith(CHROM + "\t"):
                continue
            p = line.split("\t")
            if p[2] != "exon" or p[6] != "+" or int(p[4]) < GENE_START or int(p[3]) > GENE_END:
                continue
            t = pat_t.search(p[8]).group(1); lr[t].append((int(p[3]), int(p[4]))); lr_gene[t] = pat_g.search(p[8]).group(1)
    res["long_read_models"] = [dict(transcript=t, gene=lr_gene[t], name=gc[t]["name"] if t in gc else "", n_exons=len(lr[t]),
                                    **classify(lr[t])) for t in sorted(lr)]
    long_exon_tx = [g for g in gencode if g["long_exon"]]
    exon_lengths = sorted({b - a + 1 for g in long_exon_tx for a, b in g["long_exon"]})
    res["long_exon_summary"] = dict(
        exon_coordinates=sorted({tuple(x) for g in long_exon_tx for x in g["long_exon"]}),
        exon_lengths_nt=exon_lengths, exon_length_mod3=[x % 3 for x in exon_lengths],
        gencode_transcripts_including=[f"{g['name']} ({g['transcript']}, {g['protein_aa']} aa)" for g in long_exon_tx],
        gencode_transcripts_skipping=[f"{g['name']} ({g['transcript']}, {g['protein_aa']} aa)" for g in gencode if g["status"].startswith("skips")],
        any_annotated_or_long_read_transcript_uses_cryptic_209696349=bool(
            any(x["uses_cryptic_209696349"] for k in ("gencode_v32", "treatment_gff3", "long_read_models") for x in res[k])),
        donors_within_200nt_used_by_any_model=sorted({d for k in ("gencode_v32", "treatment_gff3", "long_read_models") for x in res[k] for d in x["donors_within_200nt"]}))

    # ---------------- 2. reads ----------------
    rows = []; jitter = Counter()
    bam = pysam.AlignmentFile(BAM)
    for r in bam.fetch(CHROM, GENE_START, GENE_END):
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        introns, blocks = read_introns(r)
        donors = [s - 1 for s, _ in introns]
        near = [d for d in donors if abs(d - DONOR) <= NEAR]
        for d in donors:
            if abs(d - DONOR) <= 30:
                jitter[d] += 1
        skip = [(s - 1, t + 1) for s, t in introns if s - 1 < EXON_STARTS[0] and t + 1 > DONOR]
        into_acc = [t + 1 for s, t in introns if t + 1 in EXON_STARTS]
        through = any(a <= DONOR - 10 and b >= VPOS + 10 for a, b in blocks)
        in_exon = sum(max(0, min(b, DONOR) - max(a, EXON_STARTS[0]) + 1) for a, b in blocks)
        tag = lambda k: r.get_tag(k) if r.has_tag(k) else ""  # noqa: E731
        if DONOR in donors:
            cls = "canonical donor 209,696,350"
        elif CRYPTIC in donors:
            cls = "cryptic donor 209,696,349"
        elif near:
            cls = f"other donor within 200 nt ({','.join(map(str, near))})"
        elif skip:
            cls = f"skips long exon to {skip[0][1]}"
        elif through:
            cls = "unspliced through the donor"
        elif into_acc or in_exon >= 50:
            cls = "long exon evidence, donor not reached"
        else:
            cls = "no information on the long exon"
        rows.append(dict(read=r.query_name, system=tag("XF"), cell_type=tag("XT"), embryo=tag("XE"), stage=tag("XS"),
                         transcript=tag("TX"), cls=cls, donors_near=";".join(map(str, near)),
                         skip_to=skip[0][1] if skip else 0, into_long_exon_acceptor=into_acc[0] if into_acc else 0,
                         nt_in_long_exon=in_exon, start=r.reference_start + 1, end=r.reference_end))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "read_classes.tsv", sep="\t", index=False)
    pd.Series(jitter).sort_index().rename("reads").to_csv(OUT / "donor_jitter.tsv", sep="\t", index_label="donor_pos")
    inc = df.cls.isin(["canonical donor 209,696,350", "cryptic donor 209,696,349", "long exon evidence, donor not reached",
                       "unspliced through the donor"]) | df.cls.str.startswith("other donor")
    sk = df.cls.str.startswith("skips")
    df["include"] = inc; df["skip"] = sk
    by_sys = {}
    for s, g in df.groupby("system"):
        n_inc, n_sk = int(g.include.sum()), int(g.skip.sum())
        by_sys[s] = dict(reads=len(g), classes=g.cls.value_counts().to_dict(), long_exon_evidence=n_inc, skip=n_sk,
                         long_exon_inclusion=(n_inc / (n_inc + n_sk)) if n_inc + n_sk else None,
                         transcripts=g.transcript.value_counts().head(8).to_dict())
    res["reads_by_system"] = by_sys
    neu = df[df.system.isin(["neuron", "sensory neuron", "neural progenitor"])]
    res["reads_by_neural_cell_type"] = {f"{s} | {c}": dict(reads=len(g), long_exon_evidence=int(g.include.sum()), skip=int(g.skip.sum()),
                                                        canonical=int((g.cls == "canonical donor 209,696,350").sum()))
                                        for (s, c), g in neu.groupby(["system", "cell_type"]) if len(g) >= 20}
    res["reads_total"] = len(df)
    res["reads_by_class"] = df.cls.value_counts().to_dict()
    res["donor_positions_within_30nt_of_canonical"] = {int(k): int(v) for k, v in sorted(jitter.items())}
    tot_inc, tot_sk = int(df.include.sum()), int(df.skip.sum())
    res["long_exon_inclusion_all_reads"] = tot_inc / max(tot_inc + tot_sk, 1)
    (OUT / "locus.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    # ---------- print ----------
    print(json.dumps(res["long_exon_summary"], indent=1, default=str))
    for g in gencode:
        print(f"  {g['name']:9s} {g['transcript']} {g['biotype']:16s} {g['protein_aa']:5d} aa  {g['status']}  near donors {g['donors_within_200nt']}")
    print("treatment annotation:")
    for g in res["treatment_gff3"]:
        print(f"  {g['transcript']:24s} {g['source']:12s} {g['status']}  near donors {g['donors_within_200nt']}")
    print("long-read models:")
    for g in res["long_read_models"]:
        print(f"  {g['transcript']:24s} {g['gene']:18s} {g['n_exons']:3d} exons  {g['status']}  near donors {g['donors_within_200nt']}")
    print("reads by class:", json.dumps(res["reads_by_class"], indent=1))
    print("donor positions within 30 nt:", res["donor_positions_within_30nt_of_canonical"])
    for s, v in sorted(by_sys.items(), key=lambda kv: -kv[1]["reads"]):
        inc_s = "NA" if v["long_exon_inclusion"] is None else f"{v['long_exon_inclusion']:.3f}"
        print(f"  {s:18s} reads {v['reads']:5d}  long exon evidence {v['long_exon_evidence']:4d}  skip {v['skip']:4d}  inclusion {inc_s}")
    for k, v in res["reads_by_neural_cell_type"].items():
        print(f"  {k:60s} {v}")


if __name__ == "__main__":
    main()
