#!/usr/bin/env python3
"""Build the two annotations for round 1 of the ECASP redesign (see ECASP_IMPROVEMENT_PLAN_zh.md, items 5-7).

control.gff3    GENCODE v32 transcripts of the reference dataset's protein-coding genes (filtered_reference.gff3,
                every transcript type, not only "basic").
treatment.gff3  the same, plus our confident long-read transcripts (the 101,067 in the expression matrix) that are
                assigned to one of these genes, lie on the gene's chromosome and strand, and whose intron chain is
                not already present among the gene's GENCODE transcripts.

Both files use identical gene records: each gene spans the union of its GENCODE span and its kept long-read
transcripts, so create-data cuts exactly the same sequence windows for both and only the labels differ.

excluded_sites.tsv lists long-read splice sites absent from GENCODE v32 (any transcript, same strand and type) that
lie within 30 nt of a GENCODE site of the same type; they are treated as alignment jitter and must not become
positive labels (plan item 5).

Site convention (same as create-data): the exonic base next to the intron. Plus strand: donor = exon end,
acceptor = next exon start. Minus strand: donor = next exon start, acceptor = exon end.

Usage:
  python build_merged_annotation.py --out-dir /home2/xyf/project/OpenSpliceAI/redesign_20261008/annotation
"""
import argparse
import bisect
import json
import re
from collections import defaultdict, Counter
from pathlib import Path

GENCODE_GFF3 = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/filtered_reference.gff3"
GENCODE_GTF_ALL = "/home1/xyf/data/openspliceai_data/gtf/reference_gtf/genes.gtf"
LR_GTF = "/home2/xyf/project/OpenSpliceAI/Final_data/20260110_OUT.transcript_models_reid.sorted.gtf"
LR_CLASS = "/home2/xyf/project/OpenSpliceAI/Final_data/20260110_final_matrix_classification.in_new_h5ad.txt"
TEST = {"chr1", "chr3", "chr5", "chr7", "chr9"}
VAL = {"chr6", "chr11"}
JITTER = 30


def split_of(chrom):
    return "test" if chrom in TEST else ("validation" if chrom in VAL else "train")


def attrs_gff3(s):
    return dict(kv.split("=", 1) for kv in s.strip().split(";") if "=" in kv)


def sites_of(exons, strand):
    """exons: list of (start, end). Returns (donors, acceptors)."""
    e = sorted(exons)
    d, a = [], []
    for (s1, e1), (s2, _) in zip(e[:-1], e[1:]):
        if strand == "+":
            d.append(e1); a.append(s2)
        else:
            d.append(s2); a.append(e1)
    return d, a


def intron_chain(exons):
    e = sorted(exons)
    return tuple((e1, s2) for (_, e1), (s2, _) in zip(e[:-1], e[1:]))


def read_gencode_gff3():
    genes, tx_gene, exons = {}, {}, defaultdict(list)
    with open(GENCODE_GFF3) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            if p[2] == "gene":
                a = attrs_gff3(p[8])
                if a.get("gene_biotype") == "protein_coding":
                    genes[a["ID"]] = dict(chrom=p[0], start=int(p[3]), end=int(p[4]), strand=p[6],
                                          name=a.get("gene_name", a["ID"]))
            elif p[2] == "mRNA":
                a = attrs_gff3(p[8])
                tx_gene[a["ID"]] = a["Parent"]
            elif p[2] == "exon":
                a = attrs_gff3(p[8])
                for par in a["Parent"].split(","):
                    exons[par].append((int(p[3]), int(p[4])))
    tx = {t: g for t, g in tx_gene.items() if g in genes and t in exons}
    return genes, tx, exons


def read_gencode_all_sites():
    ex, info = defaultdict(list), {}
    with open(GENCODE_GTF_ALL) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if p[2] != "exon":
                continue
            t = p[8].split('transcript_id "', 1)[1].split('"', 1)[0]
            ex[t].append((int(p[3]), int(p[4]))); info[t] = (p[0], p[6])
    sites = defaultdict(set)  # (chrom, strand, cls) -> positions; cls 1 acceptor, 2 donor
    for t, e in ex.items():
        c, s = info[t]
        d, a = sites_of(e, s)
        sites[(c, s, 2)].update(d); sites[(c, s, 1)].update(a)
    return sites


def read_long_read():
    cls = {}
    with open(LR_CLASS) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ii, ig, ic = hdr.index("isoform"), hdr.index("associated_gene"), hdr.index("structural_category")
        for line in f:
            p = line.rstrip("\n").split("\t")
            cls[p[ii]] = (p[ig], p[ic])
    ex, info = defaultdict(list), {}
    pat = re.compile(r'transcript_id "([^"]+)"')
    with open(LR_GTF) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 9)
            if len(p) < 9 or p[2] != "exon":
                continue
            t = pat.search(p[8]).group(1)
            if t in cls:
                ex[t].append((int(p[3]), int(p[4]))); info[t] = (p[0], p[6])
    return cls, ex, info


def write_gff3(path, genes, span, gene_tx, exons, source):
    with open(path, "w") as f:
        f.write("##gff-version 3\n")
        order = sorted(genes, key=lambda g: (genes[g]["chrom"], span[g][0], g))
        for g in order:
            gi = genes[g]; s, e = span[g]
            f.write(f"{gi['chrom']}\tmerged\tgene\t{s}\t{e}\t.\t{gi['strand']}\t.\t"
                    f"ID={g};gene_id={g};gene_name={gi['name']};gene_biotype=protein_coding\n")
            for t in gene_tx[g]:
                ex = sorted(exons[t])
                f.write(f"{gi['chrom']}\t{source[t]}\tmRNA\t{ex[0][0]}\t{ex[-1][1]}\t.\t{gi['strand']}\t.\t"
                        f"ID={t};Parent={g};transcript_id={t};transcript_source={source[t]}\n")
                for k, (a, b) in enumerate(ex):
                    f.write(f"{gi['chrom']}\t{source[t]}\texon\t{a}\t{b}\t.\t{gi['strand']}\t.\t"
                            f"ID={t}.exon{k + 1};Parent={t}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    genes, gtx, gex = read_gencode_gff3()
    print(f"GENCODE protein-coding genes {len(genes)}, transcripts {len(gtx)}", flush=True)
    gen_all = read_gencode_all_sites()
    cls, lex, linfo = read_long_read()
    print(f"long-read confident transcripts {len(cls)}, with exon records {len(lex)}", flush=True)

    gene_chains = defaultdict(set)
    gene_tx_ctrl = defaultdict(list)
    for t, g in gtx.items():
        gene_tx_ctrl[g].append(t)
        gene_chains[g].add(intron_chain(gex[t]))

    reasons = Counter(); kept_by_cat = Counter(); gene_tx_lr = defaultdict(list)
    for t, (g, cat) in cls.items():
        if t not in lex:
            reasons["no exon record"] += 1; continue
        if g not in genes:
            reasons["not assigned to a reference protein-coding gene"] += 1; continue
        c, s = linfo[t]
        if c != genes[g]["chrom"] or s != genes[g]["strand"]:
            reasons["chromosome or strand differs from its gene"] += 1; continue
        ch = intron_chain(lex[t])
        if not ch:
            reasons["single exon (no splice sites)"] += 1; continue
        if ch in gene_chains[g]:
            reasons["intron chain already in GENCODE or another kept transcript"] += 1; continue
        gene_chains[g].add(ch)
        gene_tx_lr[g].append(t); kept_by_cat[cat] += 1
    reasons["kept"] = sum(kept_by_cat.values())
    print("long-read transcripts:", dict(reasons), flush=True)

    # union gene spans, identical in both files
    span = {}
    for g, gi in genes.items():
        s, e = gi["start"], gi["end"]
        for t in gene_tx_lr[g]:
            ex = lex[t]; s = min(s, min(a for a, _ in ex)); e = max(e, max(b for _, b in ex))
        span[g] = (s, e)
    extended = sum(span[g] != (genes[g]["start"], genes[g]["end"]) for g in genes)
    added_bp = sum((span[g][1] - span[g][0]) - (genes[g]["end"] - genes[g]["start"]) for g in genes)

    # site sets and jitter exclusion
    sorted_gen = {k: sorted(v) for k, v in gen_all.items()}
    ctrl_sites, treat_sites, novel, excluded = set(), set(), set(), []
    for g in genes:
        gi = genes[g]
        for t in gene_tx_ctrl[g]:
            d, a = sites_of(gex[t], gi["strand"])
            ctrl_sites.update((g, gi["chrom"], gi["strand"], 2, x) for x in d)
            ctrl_sites.update((g, gi["chrom"], gi["strand"], 1, x) for x in a)
        for t in gene_tx_lr[g]:
            d, a = sites_of(lex[t], gi["strand"])
            for k, xs in ((2, d), (1, a)):
                for x in xs:
                    key = (gi["chrom"], gi["strand"], k)
                    treat_sites.add((g, gi["chrom"], gi["strand"], k, x))
                    if x in gen_all.get(key, ()):
                        continue
                    novel.add((g, gi["chrom"], gi["strand"], k, x))
    treat_sites |= ctrl_sites
    for (g, c, s, k, x) in sorted(novel):
        arr = sorted_gen.get((c, s, k), [])
        i = bisect.bisect_left(arr, x)
        dist = min([abs(arr[j] - x) for j in (i - 1, i) if 0 <= j < len(arr)] or [10 ** 9])
        if dist <= JITTER:
            excluded.append((c, s, "donor" if k == 2 else "acceptor", x, g, dist))
    with open(out / "excluded_sites.tsv", "w") as f:
        f.write("chrom\tstrand\ttype\tpos\tgene\tdistance_to_nearest_gencode_site\n")
        for r in excluded:
            f.write("\t".join(map(str, r)) + "\n")

    source = {t: "GENCODE_v32" for t in gtx}
    source.update({t: "long_read" for g in gene_tx_lr for t in gene_tx_lr[g]})
    lex_all = dict(gex); lex_all.update({t: lex[t] for g in gene_tx_lr for t in gene_tx_lr[g]})
    write_gff3(out / "control.gff3", genes, span, gene_tx_ctrl, lex_all, source)
    gene_tx_treat = {g: gene_tx_ctrl[g] + gene_tx_lr[g] for g in genes}
    write_gff3(out / "treatment.gff3", genes, span, gene_tx_treat, lex_all, source)

    def by_split(sites):
        return dict(Counter(split_of(x[1]) for x in sites))
    excl_keys = {(c, s, 2 if ty == "donor" else 1, x) for c, s, ty, x, _, _ in excluded}
    novel_kept = {x for x in novel if (x[1], x[2], x[3], x[4]) not in excl_keys}
    summary = dict(
        genes=len(genes), gencode_transcripts=len(gtx), long_read_transcripts=dict(reasons),
        long_read_kept_by_structural_category=dict(kept_by_cat),
        genes_with_long_read_transcripts=sum(1 for g in genes if gene_tx_lr[g]),
        genes_span_extended=extended, total_bp_added_by_span_extension=added_bp,
        control_sites=len(ctrl_sites), control_sites_by_split=by_split(ctrl_sites),
        treatment_sites=len(treat_sites), treatment_sites_by_split=by_split(treat_sites),
        novel_sites=len(novel), novel_sites_by_split=by_split(novel),
        novel_sites_excluded_as_jitter=len(excluded),
        novel_sites_kept=len(novel_kept), novel_sites_kept_by_split=by_split(novel_kept),
        note="Site counts are before create-data's canonical-motif filter (GT-AG, GC-AG, AT-AC), which removes further sites.")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
