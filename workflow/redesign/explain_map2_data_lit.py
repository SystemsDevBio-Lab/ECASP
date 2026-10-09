#!/usr/bin/env python3
"""MAP2 variant chr2:209,696,351 G>T, model-independent ground truth, part 5: published NOVA data checked directly.

All inputs are public files downloaded beforehand into a directory given on the command line (treated as data only):
  GSE69710_NOVA1_CLIP_clusters_BC2C10.bed.gz, GSE69710_NOVA2_CLIP_clusters_BC2C10.bed.gz
      NOVA1 and NOVA2 HITS-CLIP clusters, E18.5 mouse cortex (Saito et al. 2016 eLife, GEO GSE69710), mm10
  map2_mm10.json            UCSC mm10 curated RefSeq track over chr1:66.20-66.50 Mb (mouse Map2 exon structure)
  GSE138766_NOVA2_vs_other_leafcutter_annotated_results.xlsx
      LeafCutter results, human neural stem cells, NOVA2 siRNA vs. other siRNAs (Mattioli et al. 2020 AJHG, GEO GSE138766),
      GRCh37 coordinates (converted here to GRCh38 by the constant MAP2-locus offset 864,724, checked on ClinVar
      variant 2552270: GRCh38 209,696,347 = GRCh37 210,561,071)
  lic_s1.txt                pdftotext of Licatalosi et al. 2008 Nature supplementary PDF 1 (Supplemental Fig. 7)
  jelen_st004               Jelen et al. 2007 PLoS Genet Table S4 (88 validated mouse Nova alternative exons), .doc
Checks
 1. Mouse long exon orthologous to human 209,692,625-209,696,350: NM_001310634.1 exon 66,412,407-66,416,147 (3,741 nt);
    donor context identical to human (...GGGTGGACACTCAAG|GTGTGC). Every NOVA1/NOVA2 CLIP cluster in Map2 and its
    distance to that donor and to the nearest exon boundaries.
 2. NOVA2 knockdown in human neural stem cells: all LeafCutter junctions of MAP2 with GRCh38 coordinates; the cluster
    that contains the long exon's junctions.
 3. Licatalosi 2008 Supplemental Fig. 7 (CLIP tags around 71 Nova2-regulated cassette exons): MAP2's row.
 4. Jelen 2007 Table S4: whether Map2/Mtap2 is among the 88 validated Nova exons.
Output: R2/explain/map2_data/lit.json
Usage: python -I explain_map2_data_lit.py <download_dir>     (needs pandas with openpyxl)
"""
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

OUT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2/explain/map2_data")
MM_DONOR, MM_EXON = 66416147, (66412407, 66416147)
HG_OFFSET = 864724


def main():
    dl = Path(sys.argv[1]); res = {}
    # 1. CLIP clusters in mouse Map2
    d = json.load(open(dl / "map2_mm10.json"))
    tx = [r for r in d["ncbiRefSeqCurated"] if r["name"] == "NM_001310634.1"][0]
    st = [int(x) for x in tx["exonStarts"].strip(",").split(",")]; en = [int(x) for x in tx["exonEnds"].strip(",").split(",")]
    exons = [(s + 1, e) for s, e in zip(st, en)]
    assert MM_EXON in exons
    allt = [r for r in d["ncbiRefSeqCurated"] if r["name2"] == "Map2"]
    lo, hi = min(r["txStart"] for r in allt), max(r["txEnd"] for r in allt)  # union span of mouse Map2 RefSeq transcripts
    clip = {}
    for prot in ("NOVA1", "NOVA2"):
        rows = []
        for line in gzip.open(dl / f"GSE69710_{prot}_CLIP_clusters_BC2C10.bed.gz", "rt"):
            c, a, b, name, score, strand = line.split()[:6]
            a, b = int(a) + 1, int(b)
            if c != "chr1" or b < lo or a > hi or strand != "+":
                continue
            don = min(((a - y, k + 1) for k, (x, y) in enumerate(exons)), key=lambda t: abs(t[0]))
            acc = min(((x - b, k + 1) for k, (x, y) in enumerate(exons)), key=lambda t: abs(t[0]))
            rows.append(dict(start=a, end=b, score=int(score), in_exon=[k + 1 for k, (x, y) in enumerate(exons) if a <= y and b >= x],
                             offset_from_long_exon_donor=a - MM_DONOR, nearest_donor=dict(exon=don[1], offset=don[0]),
                             nearest_acceptor=dict(exon=acc[1], offset=acc[0])))
        near = [r for r in rows if -500 <= r["offset_from_long_exon_donor"] <= 1000]
        clip[prot] = dict(clusters_in_Map2=len(rows), clusters_within_minus500_plus1000_of_long_exon_donor=len(near),
                          closest_to_long_exon_donor=min(rows, key=lambda r: abs(r["offset_from_long_exon_donor"])) if rows else None,
                          clusters=rows)
    res["mouse_exons_NM_001310634.1"] = [f"exon{k + 1} {a}-{b} ({b - a + 1} nt)" for k, (a, b) in enumerate(exons)]
    res["nova_clip_E18_5_cortex_GSE69710"] = clip

    # 2. NOVA2 knockdown, human neural stem cells
    lc = pd.read_excel(dl / "GSE138766_NOVA2_vs_other_leafcutter_annotated_results.xlsx")
    m = lc[lc.genes.astype(str) == "MAP2"].copy()
    p = m.intron.str.split(":", expand=True)
    m["donor_grch38"] = p[1].astype(int) - HG_OFFSET; m["acceptor_grch38"] = p[2].astype(int) - HG_OFFSET; m["cluster"] = p[3]
    m = m.rename(columns={"NOVA2": "psi_siNOVA2", "other": "psi_other_siRNAs", "deltapsi": "deltapsi_other_minus_siNOVA2"})
    cols = ["cluster", "donor_grch38", "acceptor_grch38", "p.adjust", "psi_siNOVA2", "psi_other_siRNAs", "deltapsi_other_minus_siNOVA2"]
    m = m.sort_values(["cluster", "donor_grch38", "acceptor_grch38"])
    res["nova2_knockdown_hNSC_GSE138766"] = dict(
        note="LeafCutter junction usage within each cluster; donor = last exonic base, acceptor = first exonic base (GRCh38)",
        junctions=m[cols].to_dict("records"))
    key = m[(m.donor_grch38 == 209696350) | ((m.donor_grch38 == 209680827) & m.acceptor_grch38.isin([209700277, 209696542, 209692625, 209692637]))]
    res["nova2_knockdown_long_exon_junctions"] = key[cols].to_dict("records")

    # 3. Licatalosi 2008 Supplemental Fig. 7: panel with CLIP tags near the alternative exon 5' splice site (inclusion)
    txt = (dl / "lic_s1.txt").read_text()
    blk = txt[txt.index("Supplemental Figure 7g"):txt.index("Supplemental Figure 7h")]
    genes = blk.split("Pre-mRNA", 1)[1].split("Total", 1)[0].split()
    n = len(genes)
    tot = [int(x) for x in re.findall(r"\b\d+\b", blk.split("Total", 1)[1].split("Tags -500", 1)[0])][:n]
    after = blk.split("5' SS", 1)[1]
    ints = re.findall(r"(?<![\d.])\d+(?![\d.])", after.split("Fraction", 1)[0])[:n]
    fr = re.findall(r"\d\.\d\d", after)[:n]
    i = genes.index("MAP2")
    res["licatalosi_2008_suppl_fig7"] = dict(
        legend="Supplemental Fig. 7. a-h, closeup views from Figure 2a of all CLIP tags present in regions R1-R4 from 71 Nova-dependent exon excluded (a-d) and included (e-h) alternatively spliced transcripts.",
        panel="exon inclusion, region around the alternative exon 5' splice site (tags -500 to +1000 nt)",
        transcripts_in_panel=n, map2=dict(total_tags=tot[i] if i < len(tot) else None, tags_near_alt_exon_5ss=int(ints[i]) if i < len(ints) else None,
                                          fraction=float(fr[i]) if i < len(fr) else None),
        caveat="the supplement names the gene only; which MAP2 exon is the Nova-regulated cassette exon is not stated")

    # 4. Jelen 2007 Table S4
    s = subprocess.run(["strings", "-n", "2", str(dl / "jelen_st004")], capture_output=True, text=True).stdout
    res["jelen_2007_table_S4_mentions_Map2_or_Mtap2"] = bool(re.search(r"\b(Map2|Mtap2|MAP2|MTAP2)\b", s))
    res["jelen_2007_table_S4_mentions_Map4"] = bool(re.search(r"\bMap4\b", s))
    (OUT / "lit.json").write_text(json.dumps(res, indent=1, default=str))

    for prot, v in clip.items():
        print(f"{prot}: clusters in Map2 {v['clusters_in_Map2']}, within -500..+1000 of the long-exon donor {v['clusters_within_minus500_plus1000_of_long_exon_donor']}, "
              f"closest {v['closest_to_long_exon_donor']}")
    print("NOVA2 knockdown, long-exon junctions:"); print(key[cols].to_string(index=False))
    print("all MAP2 LeafCutter junctions:"); print(m[cols].to_string(index=False))
    print("Licatalosi 2008 Suppl. Fig. 7g:", json.dumps(res["licatalosi_2008_suppl_fig7"]["map2"]), "of", n, "transcripts")
    print("Jelen 2007 Table S4 mentions Map2/Mtap2:", res["jelen_2007_table_S4_mentions_Map2_or_Mtap2"], "| Map4:", res["jelen_2007_table_S4_mentions_Map4"])


if __name__ == "__main__":
    main()
