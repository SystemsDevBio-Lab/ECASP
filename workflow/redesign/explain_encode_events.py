#!/usr/bin/env python3
"""ENCODE RBP knockdown splicing tables -> events mapped onto our splice sites (GRCh38).

Input: external/encode_kd/manifest.tsv and the unpacked rMATS tables (hg19), written by explain_encode_download.py.
These files are untrusted data: run this script with python -I; it only parses tab-separated numbers and names.

Steps
  1. Skipped-exon (SE) events: the cassette exon's acceptor and donor, the upstream exon's donor and the downstream
     exon's acceptor (transcript orientation), as 1-based hg19 positions of the exon-side boundary base, which is the
     convention of round2/usage/sites.tsv (plus strand: acceptor = exon start, donor = exon end; minus strand: donor =
     exon start, acceptor = exon end).
     Alternative 5' and 3' splice site events (A5SS, A3SS): the long-form and short-form alternative sites.
  2. Lift hg19 -> GRCh38 with the UCSC chain file (point liftover; highest-scoring chain that covers the base; the
     strand flips on reverse chains). Implemented here because pyliftover is not installed.
  3. Match every lifted site to sites.tsv by chromosome, strand, type and position.
  4. Which rMATS sample is the knockdown: for every experiment, the target RBP's own junction reads (summed over its
     events, divided by all junction reads) in sample 1 versus sample 2. A knockdown lowers the target's mRNA, so this
     ratio tells which sample is the knockdown and how strong the knockdown is at the mRNA level.
  5. Per experiment and event: PSI per sample (mean of replicates), dPSI = knockdown minus control, rMATS P and FDR,
     junction counts.

Output (R2/explain/encode_kd/): events_se.tsv.gz, events_alt.tsv.gz (unique events with site indices, -1 = no match),
experiments.tsv (one row per rMATS file with the knockdown-side check), obs_se.npz / obs_alt.npz (per experiment and
event observations, only events whose two sites of interest matched our sites).
Usage: python -I explain_encode_events.py [--kind rMATS]
"""
import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/external/encode_kd")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/encode_kd"
CHAIN = Path("/home1/xyf/.pyliftover/hg19ToHg38.over.chain.gz")


class Chain:
    """Point liftover hg19 -> hg38 (0-based positions)."""

    def __init__(self, path):
        self.by_chrom = defaultdict(list)  # tName -> list of (score, tstarts, tends, qstarts, qname, qstrand, qsize)
        with gzip.open(path, "rt") as f:
            cur = None
            for line in f:
                p = line.split()
                if not p:
                    continue
                if p[0] == "chain":
                    if cur:
                        self._close(cur)
                    score, tname, tstart = float(p[1]), p[2], int(p[5])
                    qname, qsize, qstrand, qstart = p[7], int(p[8]), p[9], int(p[10])
                    cur = dict(score=score, tname=tname, qname=qname, qsize=qsize, qstrand=qstrand, t=tstart, q=qstart,
                               ts=[], te=[], qs=[])
                else:
                    size = int(p[0])
                    cur["ts"].append(cur["t"]); cur["te"].append(cur["t"] + size); cur["qs"].append(cur["q"])
                    if len(p) == 3:
                        cur["t"] += size + int(p[1]); cur["q"] += size + int(p[2])
            if cur:
                self._close(cur)

    def _close(self, c):
        self.by_chrom[c["tname"]].append((c["score"], np.array(c["ts"]), np.array(c["te"]), np.array(c["qs"]),
                                          c["qname"], c["qstrand"], c["qsize"]))

    def lift(self, chrom, pos0):
        """pos0: int array of 0-based hg19 positions on chrom -> (qchrom list, qpos0 array, flipped bool array)."""
        n = len(pos0); best = np.full(n, -np.inf); qc = np.array([""] * n, dtype=object); qp = np.full(n, -1); fl = np.zeros(n, bool)
        for score, ts, te, qs, qname, qstrand, qsize in self.by_chrom.get(chrom, []):
            k = np.searchsorted(ts, pos0, "right") - 1
            ok = (k >= 0)
            k = np.clip(k, 0, None)
            ok &= pos0 < te[k]
            ok &= score > best
            if not ok.any():
                continue
            q = qs[k] + (pos0 - ts[k])
            if qstrand == "-":
                q = qsize - 1 - q
            best[ok] = score; qc[ok] = qname; qp[ok] = q[ok]; fl[ok] = qstrand == "-"
        return qc, qp, fl


def psi_mean(s):
    v = [float(x) for x in str(s).split(",") if x not in ("NA", "nan", "")]
    return float(np.mean(v)) if v else np.nan


def count_sum(s):
    return float(sum(int(x) for x in str(s).split(",") if x not in ("NA", "")))


def se_sites(df):
    """Exon-side boundary bases (1-based hg19) of the SE event, transcript orientation."""
    plus = df.strand.values == "+"
    s1, e1 = df.exonStart_0base.values + 1, df.exonEnd.values
    ues, uee = df.upstreamES.values + 1, df.upstreamEE.values  # lower-coordinate flanking exon
    des, dee = df.downstreamES.values + 1, df.downstreamEE.values  # higher-coordinate flanking exon
    return dict(cas_acc=np.where(plus, s1, e1), cas_don=np.where(plus, e1, s1),
                up_don=np.where(plus, uee, des), dn_acc=np.where(plus, des, uee))


def alt_sites(df, kind):
    """A5SS: alternative donors (long-form and short-form); A3SS: alternative acceptors. 1-based hg19."""
    plus = df.strand.values == "+"
    ls, le = df.longExonStart_0base.values + 1, df.longExonEnd.values
    ss, se = df.shortES.values + 1, df.shortEE.values
    if kind == "A5SS":  # donor at the exon end on +, at the exon start on -
        return dict(long_site=np.where(plus, le, ls), short_site=np.where(plus, se, ss))
    return dict(long_site=np.where(plus, ls, le), short_site=np.where(plus, ss, se))  # A3SS acceptors


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", default="rMATS"); args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(EXT / "manifest.tsv", sep="\t")
    man = man[man.kind == args.kind].reset_index(drop=True)
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    key = {(c, s, t, int(p)): i for i, (c, s, t, p) in enumerate(zip(sites.chrom, sites.strand, sites.type, sites.pos))}
    chain = Chain(CHAIN)

    se_cols = ["chr", "strand", "exonStart_0base", "exonEnd", "upstreamES", "upstreamEE", "downstreamES", "downstreamEE"]
    alt_cols = ["chr", "strand", "longExonStart_0base", "longExonEnd", "shortES", "shortEE", "flankingES", "flankingEE"]
    se_ev, alt_ev = {}, {}
    rows_se, rows_alt, exps = [], [], []
    for fi, r in man.iterrows():
        d = Path(r["dir"])
        se = pd.read_csv(d / "SE.MATS.JunctionCountOnly.txt", sep="\t")
        se = se.loc[:, ~se.columns.duplicated()]
        sym = se.geneSymbol.astype(str).str.strip('"')
        c1 = se.IJC_SAMPLE_1.map(count_sum) + se.SJC_SAMPLE_1.map(count_sum)
        c2 = se.IJC_SAMPLE_2.map(count_sum) + se.SJC_SAMPLE_2.map(count_sum)
        tgt = (sym == r.target).values
        frac1 = c1[tgt].sum() / max(c1.sum(), 1); frac2 = c2[tgt].sum() / max(c2.sum(), 1)
        exps.append(dict(file_index=fi, accession=r.accession, target=r.target, cell=r.cell, assay=r.assay, batch=r.batch,
                         experiment=r.experiment, target_events=int(tgt.sum()), target_reads_s1=float(c1[tgt].sum()),
                         target_reads_s2=float(c2[tgt].sum()), target_frac_ratio_s1_over_s2=float(frac1 / frac2) if frac2 > 0 else np.nan,
                         n_se=len(se)))
        for name, df, cols, store, rows in (("SE", se, se_cols, se_ev, rows_se),):
            keys = list(zip(*[df[c].values for c in cols]))
            eid = np.array([store.setdefault(k, len(store)) for k in keys])
            rows.append(pd.DataFrame(dict(file_index=fi, event=eid, gene=sym.values,
                                          psi1=df.IncLevel1.map(psi_mean).values, psi2=df.IncLevel2.map(psi_mean).values,
                                          dpsi_rmats=df.IncLevelDifference.values.astype(float), pval=df.PValue.values.astype(float),
                                          fdr=df.FDR.values.astype(float),
                                          ijc1=df.IJC_SAMPLE_1.map(count_sum).values, sjc1=df.SJC_SAMPLE_1.map(count_sum).values,
                                          ijc2=df.IJC_SAMPLE_2.map(count_sum).values, sjc2=df.SJC_SAMPLE_2.map(count_sum).values)))
        for kind in ("A5SS", "A3SS"):
            df = pd.read_csv(d / f"{kind}.MATS.JunctionCountOnly.txt", sep="\t"); df = df.loc[:, ~df.columns.duplicated()]
            keys = [(kind,) + k for k in zip(*[df[c].values for c in alt_cols])]
            eid = np.array([alt_ev.setdefault(k, len(alt_ev)) for k in keys])
            rows_alt.append(pd.DataFrame(dict(file_index=fi, event=eid, gene=df.geneSymbol.astype(str).str.strip('"').values,
                                              psi1=df.IncLevel1.map(psi_mean).values, psi2=df.IncLevel2.map(psi_mean).values,
                                              dpsi_rmats=df.IncLevelDifference.values.astype(float), pval=df.PValue.values.astype(float),
                                              fdr=df.FDR.values.astype(float),
                                              ijc1=df.IJC_SAMPLE_1.map(count_sum).values, sjc1=df.SJC_SAMPLE_1.map(count_sum).values,
                                              ijc2=df.IJC_SAMPLE_2.map(count_sum).values, sjc2=df.SJC_SAMPLE_2.map(count_sum).values)))
        if (fi + 1) % 25 == 0:
            print(f"  parsed {fi + 1}/{len(man)} files; unique SE events {len(se_ev)}, alternative-site events {len(alt_ev)}", flush=True)

    def lift_and_match(ev, site_fn, cols, types):
        E = pd.DataFrame(list(ev.keys()), columns=cols)
        pos = site_fn(E)
        out = E.copy(); stats = {}
        for nm, typ in types.items():
            p1 = pos[nm]; idx = np.full(len(E), -1); qpos = np.full(len(E), -1); qchr = np.array([""] * len(E), dtype=object)
            for chrom in E.chr.unique():
                m = (E.chr == chrom).values
                qc, qp, fl = chain.lift(chrom, p1[m] - 1)
                strand = E.strand.values[m]
                strand2 = np.where(fl, np.where(strand == "+", "-", "+"), strand)
                qpos[m] = qp + 1; qchr[m] = qc
                idx[m] = [key.get((c, s, typ, int(p)), -1) for c, s, p in zip(qc, strand2, qp + 1)]
            out[f"{nm}_hg38"] = qpos; out[f"{nm}_chr38"] = qchr; out[f"{nm}_site"] = idx
            stats[nm] = dict(lifted=float((qpos > 0).mean()), matched=float((idx >= 0).mean()))
        return out, stats

    E_se, st_se = lift_and_match(se_ev, se_sites, se_cols,
                                 dict(cas_acc="acceptor", cas_don="donor", up_don="donor", dn_acc="acceptor"))
    alt_keys = [k for k in alt_ev]
    E_alt_parts, st_alt = [], {}
    for kind in ("A5SS", "A3SS"):
        sub = {k[1:]: i for k, i in alt_ev.items() if k[0] == kind}
        Ek, st = lift_and_match(sub, lambda E, kind=kind: alt_sites(E, kind), alt_cols,
                                dict(long_site="donor" if kind == "A5SS" else "acceptor", short_site="donor" if kind == "A5SS" else "acceptor"))
        Ek.insert(0, "event", list(sub.values())); Ek.insert(1, "kind", kind); E_alt_parts.append(Ek); st_alt[kind] = st
    E_alt = pd.concat(E_alt_parts).sort_values("event").reset_index(drop=True)
    E_se.insert(0, "event", np.arange(len(E_se)))
    E_se.to_csv(OUT / "events_se.tsv.gz", sep="\t", index=False)
    E_alt.to_csv(OUT / "events_alt.tsv.gz", sep="\t", index=False)
    X = pd.DataFrame(exps); X.to_csv(OUT / "experiments.tsv", sep="\t", index=False)

    ok_se = set(E_se.event[(E_se.cas_acc_site >= 0) & (E_se.cas_don_site >= 0)])
    O = pd.concat(rows_se); O = O[O.event.isin(ok_se)]
    np.savez_compressed(OUT / "obs_se.npz", **{c: O[c].values for c in O.columns if c != "gene"}, gene=O.gene.values.astype(str))
    ok_alt = set(E_alt.event[(E_alt.long_site_site >= 0) & (E_alt.short_site_site >= 0)])
    A = pd.concat(rows_alt); A = A[A.event.isin(ok_alt)]
    np.savez_compressed(OUT / "obs_alt.npz", **{c: A[c].values for c in A.columns if c != "gene"}, gene=A.gene.values.astype(str))
    summ = dict(files=len(man), unique_se_events=len(E_se), se_lift_match=st_se, se_events_both_cassette_sites_matched=len(ok_se),
                se_rows_kept=len(O), unique_alt_events=len(E_alt), alt_lift_match=st_alt, alt_events_both_sites_matched=len(ok_alt),
                alt_rows_kept=len(A),
                knockdown_side=dict(files_with_target_reads=int((X.target_reads_s1 + X.target_reads_s2 > 0).sum()),
                                    median_ratio_s1_over_s2=float(np.nanmedian(X.target_frac_ratio_s1_over_s2)),
                                    files_ratio_below_1=int((X.target_frac_ratio_s1_over_s2 < 1).sum()),
                                    files_ratio_above_1=int((X.target_frac_ratio_s1_over_s2 > 1).sum())))
    (OUT / "events_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
