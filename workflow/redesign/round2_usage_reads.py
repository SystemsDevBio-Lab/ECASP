#!/usr/bin/env python3
"""Round 2 labels from reads that actually inform each splicing decision (junction evidence), for the same sites as
round2/usage/sites.tsv.

Why: the transcript-based labels (round2_usage.py) count, for each site, every read assigned to a transcript whose
model spans the site. With 3'-biased single-cell long reads most of those reads never reach the site; their
assignment to "using" or "not using" transcripts is decided by isoform quantification, not by the read. At the
MAP2 long exon the transcript-based usage of its donor is ~0.04 in every system, while junction reads show inclusion
27% in neurons vs 12% in neural progenitors.

Definition (per read, primary alignments, transcript strand from the minimap2 'ts' tag; introns = CIGAR N):
  uses site p     the read has an intron that starts or ends at p (donor on +: intron start = p + 1; acceptor on +:
                  intron end = p - 1; mirrored on -)
  competes for p  the read does not use p but (a) has an intron that contains p (p is spliced out), or (b) has an
                  intron sharing the partner end of an intron that uses p (alternative donor or acceptor); for (b) only
                  introns seen in >= 2 reads define the competition
  site_reads = reads using p; span_reads = reads using p + reads competing for p. Unspliced reads and reads that end
  before the decision do not count.
Cells: read barcode (read name before "_") and sample tag TS, matched to the short-read cell table
(cell_meta_final.aligned.tsv) by barcode overlap per sample, exactly as round2_usage.py matched samples. Conditions
are the 145 cell types of cell_types.tsv and the 15 systems (all cells of the system).
Random cell halves (crc32 of sample and barcode) give split-half counts for the reliability ceiling.

Output (round2/usage_reads/): counts.npz (site_reads, span_reads [160, sites], conditions), half_counts.npz
(R, N [145, 2, sites]), summary.json
Usage: python round2_usage_reads.py --workers 96
"""
import argparse
import json
import zlib
from collections import Counter, defaultdict
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import scipy.sparse as sp

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
R2 = BASE / "round2"
OUT = R2 / "usage_reads"
BAM = "/home2/xyf/project/PRISM/data/new_bam/20260125_merged.filtered.annotated_final_withTX.bam"
META = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/cell_meta_final.aligned.tsv"
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
CHUNK = 2_000_000
CELL = {}  # (TS, barcode) -> (cell type index or -1, system index or -1, half 0/1); filled before forking


def sample_barcodes(n_per_chrom=400_000):
    bam = pysam.AlignmentFile(BAM); bcs = defaultdict(set)
    for c in [f"chr{i}" for i in (1, 2, 6, 11, 17, 19)]:
        for k, r in enumerate(bam.fetch(c)):
            if k >= n_per_chrom:
                break
            if r.has_tag("TS"):
                bcs[r.get_tag("TS")].add(r.query_name.split("_", 1)[0])
    return bcs


def build_cell_map(ct):
    m = pd.read_csv(META, sep="\t", usecols=["cell_id", "developmental_system", "cell_type"])
    m["sample"] = m.cell_id.str.rsplit("_", n=1).str[0]; m["bc"] = m.cell_id.str.rsplit("_", n=1).str[1]
    new_sets = m.groupby("sample").bc.apply(set)
    bcs = sample_barcodes()
    smap, overlap = {}, {}
    for ts, b in bcs.items():
        best = max(new_sets.index, key=lambda n: len(b & new_sets[n]))
        smap[ts] = best; overlap[ts] = len(b & new_sets[best]) / max(len(b), 1)
    assert len(set(smap.values())) == len(smap), smap
    ci = {c: i for i, c in enumerate(ct.cell_type)}
    inv = {v: k for k, v in smap.items()}
    cell = {}
    for s, b, c, sy in zip(m["sample"].values, m.bc.values, m.cell_type.astype(str).values, m.developmental_system.astype(str).values):
        if s not in inv:
            continue
        ts = inv[s]
        cell[(ts, b)] = (ci.get(c, -1), SYSTEMS.index(sy) if sy in SYSTEMS else -1, zlib.crc32(f"{s}_{b}".encode()) & 1)
    return cell, smap, overlap


def worker(task):
    chrom, start, end = task
    bam = pysam.AlignmentFile(BAM); cnt = Counter(); stats = Counter()
    for r in bam.fetch(chrom, start, end):
        if r.reference_start < start or r.reference_start >= end:
            continue
        if r.is_secondary or r.is_supplementary or r.is_unmapped:
            continue
        stats["reads"] += 1
        cig = r.cigartuples
        if not any(op == 3 for op, _ in cig):
            stats["unspliced"] += 1; continue
        if not r.has_tag("TS") or not r.has_tag("ts"):
            stats["no_tag"] += 1; continue
        key = (r.get_tag("TS"), r.query_name.split("_", 1)[0])
        c = CELL.get(key)
        if c is None:
            stats["no_cell"] += 1; continue
        pos = r.reference_start; introns = []
        for op, ln in cig:
            if op == 3:
                introns.append((pos + 1, pos + ln))  # 1-based inclusive intron
            if op in (0, 2, 3, 7, 8):
                pos += ln
        read_plus = not r.is_reverse
        strand = "+" if (r.get_tag("ts") == "+") == read_plus else "-"
        cnt[(strand, tuple(introns), c[0], c[1], c[2])] += 1
        stats["counted"] += 1
    return chrom, cnt, stats


def site_counts(chrom, chains, counts_ct, counts_sys, counts_half, sites_c):
    """chains: list of (strand, introns); counts_*: sparse [n_chains, conditions]; sites_c: DataFrame (index = site id)"""
    site_id = {(s, t, int(p)): i for i, s, t, p in zip(sites_c.index, sites_c.strand, sites_c.type, sites_c.pos)}
    # distinct introns with total read counts
    tot = np.asarray(counts_ct.sum(1)).ravel() + 0  # cell-type reads only for the threshold
    tot_sys = np.asarray(counts_sys.sum(1)).ravel()
    tot = np.maximum(tot, tot_sys)
    intr_index = {}; intr_list = []; intr_reads = []; chain_intr = []
    for k, (strand, ints) in enumerate(chains):
        ids = []
        for iv in ints:
            key = (strand, iv)
            j = intr_index.get(key)
            if j is None:
                j = len(intr_list); intr_index[key] = j; intr_list.append(key); intr_reads.append(0.0)
            intr_reads[j] += tot[k]; ids.append(j)
        chain_intr.append(ids)
    intr_reads = np.asarray(intr_reads)
    # intron -> site pairs: kind 2 = uses, 1 = competes
    use_pairs, comp_pairs = [], []
    by_end, by_start = defaultdict(list), defaultdict(list)
    for j, (strand, (s, e)) in enumerate(intr_list):
        start_type = "donor" if strand == "+" else "acceptor"   # site at s - 1
        end_type = "acceptor" if strand == "+" else "donor"     # site at e + 1
        a = site_id.get((strand, start_type, s - 1)); b = site_id.get((strand, end_type, e + 1))
        if a is not None:
            use_pairs.append((j, a))
        if b is not None:
            use_pairs.append((j, b))
        if intr_reads[j] >= 2:
            if a is not None:
                by_end[(strand, e)].append((j, a))
            if b is not None:
                by_start[(strand, s)].append((j, b))
    # (b) alternative donor/acceptor sharing a partner end: every intron ending (starting) at the same coordinate
    end_lookup, start_lookup = defaultdict(list), defaultdict(list)
    for j, (strand, (s, e)) in enumerate(intr_list):
        end_lookup[(strand, e)].append(j); start_lookup[(strand, s)].append(j)
    for key, lst in by_end.items():
        sites_here = {a for _, a in lst}
        for j in end_lookup[key]:
            for a in sites_here:
                comp_pairs.append((j, a))
    for key, lst in by_start.items():
        sites_here = {b for _, b in lst}
        for j in start_lookup[key]:
            for b in sites_here:
                comp_pairs.append((j, b))
    # (a) introns that contain a site position
    for strand in ("+", "-"):
        sc = sites_c[sites_c.strand == strand]
        if len(sc) == 0:
            continue
        P = sc.pos.values.astype(np.int64); order = np.argsort(P); P = P[order]; ids = sc.index.values[order]
        js = [j for j, (st, _) in enumerate(intr_list) if st == strand]
        if not js:
            continue
        S = np.array([intr_list[j][1][0] for j in js]); E = np.array([intr_list[j][1][1] for j in js])
        lo = np.searchsorted(P, S, "left"); hi = np.searchsorted(P, E, "right")
        for j, l, h in zip(js, lo, hi):
            for q in range(l, h):
                comp_pairs.append((j, int(ids[q])))
    # chain-level: uses beats competes; one count per read and site
    n_ch = len(chains); n_s = sites_c.index.max() + 1
    def chain_site(pairs):
        if not pairs:
            return sp.csr_matrix((n_ch, n_s), dtype=np.float32)
        pj = np.array(pairs, dtype=np.int64)
        intr2site = sp.csr_matrix((np.ones(len(pj), np.float32), (pj[:, 0], pj[:, 1])), shape=(len(intr_list), n_s))
        rows = np.concatenate([[k] * len(v) for k, v in enumerate(chain_intr)]).astype(np.int64)
        cols = np.concatenate(chain_intr).astype(np.int64)
        ch2intr = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_ch, len(intr_list)))
        M = (ch2intr @ intr2site).tocsr(); M.data[:] = 1.0
        return M
    U = chain_site(use_pairs); Cm = chain_site(comp_pairs)
    Span = ((U + Cm) > 0).astype(np.float32)
    return U, Span


def main():
    global CELL
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=96); args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n_ct = len(ct)
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    CELL, smap, overlap = build_cell_map(ct)
    print("sample map", smap, "barcode overlap", {k: round(v, 3) for k, v in overlap.items()}, "cells", len(CELL), flush=True)
    bam = pysam.AlignmentFile(BAM)
    chroms = sorted(set(sites.chrom))
    tasks = [(c, s, min(s + CHUNK, bam.get_reference_length(c))) for c in chroms for s in range(0, bam.get_reference_length(c), CHUNK)]
    per_chrom = defaultdict(Counter); stats = Counter()
    with mp.get_context("fork").Pool(args.workers) as pool:  # fork: workers inherit the cell map
        for k, (c, cnt, st) in enumerate(pool.imap_unordered(worker, tasks)):
            per_chrom[c].update(cnt); stats.update(st)
            if k % 100 == 0:
                print(f"chunks {k + 1}/{len(tasks)}", dict(stats), flush=True)
    print("read stats", dict(stats), flush=True)
    nS = len(sites); C = n_ct + len(SYSTEMS)
    R = np.zeros((C, nS), np.float32); N = np.zeros((C, nS), np.float32)
    RH = np.zeros((n_ct, 2, nS), np.float32); NH = np.zeros((n_ct, 2, nS), np.float32)
    for c in chroms:
        cnt = per_chrom[c]
        chain_ix = {}; rows_ct, rows_sys, rows_h = [], [], []
        for (strand, ints, ci, si, h), v in cnt.items():
            k = chain_ix.setdefault((strand, ints), len(chain_ix))
            if ci >= 0:
                rows_ct.append((k, ci, v)); rows_h.append((k, ci * 2 + h, v))
            if si >= 0:
                rows_sys.append((k, si, v))
        chains = list(chain_ix)
        def mat(rows, ncol):
            if not rows:
                return sp.csr_matrix((len(chains), ncol), dtype=np.float32)
            a = np.array(rows, dtype=np.float64)
            return sp.csr_matrix((a[:, 2].astype(np.float32), (a[:, 0].astype(np.int64), a[:, 1].astype(np.int64))), shape=(len(chains), ncol))
        Mct, Msys, Mh = mat(rows_ct, n_ct), mat(rows_sys, len(SYSTEMS)), mat(rows_h, 2 * n_ct)
        sc = sites[sites.chrom == c]
        U, Span = site_counts(c, chains, Mct, Msys, Mh, sc)
        ids = sc.index.values
        R[:n_ct, ids] = np.asarray((U[:, ids].T @ Mct).T.todense())
        N[:n_ct, ids] = np.asarray((Span[:, ids].T @ Mct).T.todense())
        R[n_ct:, ids] = np.asarray((U[:, ids].T @ Msys).T.todense())
        N[n_ct:, ids] = np.asarray((Span[:, ids].T @ Msys).T.todense())
        H_u = np.asarray((U[:, ids].T @ Mh).T.todense()); H_s = np.asarray((Span[:, ids].T @ Mh).T.todense())
        RH[:, :, ids] = H_u.reshape(n_ct, 2, -1); NH[:, :, ids] = H_s.reshape(n_ct, 2, -1)
        print(c, "chains", len(chains), "sites", len(sc), "median span reads (all cell types)", float(np.median(N[:n_ct, ids].sum(0))), flush=True)
    assert (R <= N + 1e-3).all()
    conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
    np.savez_compressed(OUT / "counts.npz", site_reads=R, span_reads=N, conditions=np.asarray(conds))
    np.savez_compressed(OUT / "half_counts.npz", R=RH, N=NH)
    old = np.load(R2 / "usage/counts.npz", allow_pickle=True); Ro, No = old["site_reads"][:n_ct], old["span_reads"][:n_ct]
    tr = ~ct.held_out.values
    pu_new = R[:n_ct][tr].sum(0) / np.maximum(N[:n_ct][tr].sum(0), 1); pu_old = Ro[tr].sum(0) / np.maximum(No[tr].sum(0), 1)
    ok = (N[:n_ct][tr].sum(0) >= 20) & (No[tr].sum(0) >= 20)
    summary = dict(read_stats=dict(stats), sample_map=smap, barcode_overlap=overlap, cells_mapped=len(CELL),
                   pairs_150_new=int((N[:n_ct] >= 150).sum()), pairs_150_old=int((No >= 150).sum()),
                   pairs_30_new=int((N[:n_ct] >= 30).sum()), pairs_30_old=int((No >= 30).sum()),
                   sites_with_any_span_new=int((N[:n_ct].sum(0) > 0).sum()),
                   pooled_usage_corr_old_new=float(np.corrcoef(pu_new[ok], pu_old[ok])[0, 1]),
                   alternative_sites_new=int(((pu_new >= 0.02) & (pu_new <= 0.98) & (N[:n_ct][tr].sum(0) >= 30)).sum()),
                   alternative_sites_old=int(((pu_old >= 0.02) & (pu_old <= 0.98) & (No[tr].sum(0) >= 30)).sum()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
