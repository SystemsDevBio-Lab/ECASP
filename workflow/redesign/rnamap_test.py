#!/usr/bin/env python3
"""Data-level RNA-map test (no model): do sites carrying an RBP's motif in a given region shift their usage in the
cell types where that RBP is high, in the direction the literature predicts? Run on both label sets.

Response per site: mean centred logit deviation over the training cell types of a group (neuron; also neural
progenitor and non-neural for contrast), centring over training cell types with >= MIN spanning reads; sites are
alternative (pooled usage 0.05-0.95) with >= 2 covered cell types in the group and >= 5 covered overall.
Predictors (transcript orientation, +-400 nt windows of site_seq_400.npy; site at index 400): motif occurrences per
100 nt in regions; donors: exon [-100,0], intron [+1,+100], intron [+101,+400]; acceptors: intron [-400,-101],
intron [-100,-1], exon [0,+100]. Motifs: NOVA YCAY, RBFOX TGCATG, PTBP TCTT, MBNL YGCY, CELF TGT, QKI ACTAAY,
ELAVL ATTTA, ESRP TGGT, SRRM4 TGC. Covariates: GC and pyrimidine fraction per region. OLS per site type and group;
t statistics with heteroscedasticity-robust (HC1) standard errors.
Usage: python rnamap_test.py
"""
import json, re, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R2 = "/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2"
EPS, MIN = 0.02, 30
MOTIFS = {"NOVA_YCAY": "[CT]CA[CT]", "RBFOX_TGCATG": "TGCATG", "PTBP_TCTT": "TCTT", "MBNL_YGCY": "[CT]GC[CT]", "CELF_TGT": "TGT",
          "QKI_ACTAAY": "ACTAA[CT]", "ELAVL_ATTTA": "ATTTA", "ESRP_TGGT": "TGGT", "SRRM4_TGC": "TGC"}
REGIONS = {"donor": {"exon[-100,0]": (300, 401), "intron[+1,+100]": (401, 501), "intron[+101,+400]": (501, 801)},
           "acceptor": {"intron[-400,-101]": (0, 300), "intron[-100,-1]": (300, 400), "exon[0,+100]": (400, 501)}}


def ols_hc1(X, y):
    X = np.column_stack([np.ones(len(X)), X]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ beta
    XtXi = np.linalg.pinv(X.T @ X); n, k = X.shape
    V = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - k)
    return beta[1:], beta[1:] / np.sqrt(np.diag(V)[1:])


def main():
    sites = pd.read_csv(f"{R2}/usage/sites.tsv", sep="\t"); ct = pd.read_csv(f"{R2}/cell_types.tsv", sep="\t"); n = len(ct)
    train = ~ct.held_out.values; sysn = ct.system.values
    groups = {"neuron": (sysn == "neuron") & train, "neural progenitor": (sysn == "neural progenitor") & train,
              "non-neural": ~np.isin(sysn, ["neuron", "neural progenitor", "sensory neuron", "schwann"]) & train}
    Q = np.load(f"{R2}/embed/site_seq_400.npy")
    seqs = ["".join("ACGTN"[c] for c in q) for q in Q]
    feats = {}
    for typ, regs in REGIONS.items():
        for rn, (a, b) in regs.items():
            sub = [s[a:b] for s in seqs]
            L = b - a
            for mn, pat in MOTIFS.items():
                rx = re.compile(f"(?={pat})")
                feats[(typ, rn, mn)] = np.array([len(rx.findall(s)) for s in sub]) * 100.0 / L
            feats[(typ, rn, "GC")] = np.array([(s.count("G") + s.count("C")) / L for s in sub])
            feats[(typ, rn, "pyrimidine")] = np.array([(s.count("C") + s.count("T")) / L for s in sub])
    out = {}
    for lab in ("usage", "usage_reads"):
        z = np.load(f"{R2}/{lab}/counts.npz", allow_pickle=True); R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
        p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS); Lg = np.log(p / (1 - p))
        cov = (N >= MIN) & train[None]
        D = Lg - np.nanmean(np.where(cov, Lg, np.nan), 1, keepdims=True)
        pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
        base = (pooled >= 0.05) & (pooled <= 0.95) & (cov.sum(1) >= 5)
        res = {}
        for typ in ("donor", "acceptor"):
            for gname, gm in groups.items():
                y = np.nanmean(np.where(cov & gm[None], D, np.nan), 1)
                m = base & (sites.type.values == typ) & ((cov & gm[None]).sum(1) >= 2) & np.isfinite(y)
                cols = [k for k in feats if k[0] == typ]
                X = np.column_stack([feats[k][m] for k in cols]); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
                beta, t = ols_hc1(X, y[m])
                res[f"{typ}/{gname}"] = {"n_sites": int(m.sum()),
                                         "t": {f"{k[1]}|{k[2]}": round(float(tt), 2) for k, tt in zip(cols, t) if k[2] not in ("GC", "pyrimidine")},
                                         "beta": {f"{k[1]}|{k[2]}": round(float(bb), 4) for k, bb in zip(cols, beta) if k[2] not in ("GC", "pyrimidine")}}
        out[lab] = res
    json.dump(out, open(f"{R2}/usage_reads/rnamap_test.json", "w"), indent=1)
    for lab, res in out.items():
        print("=====", lab)
        for k, v in res.items():
            sel = {kk: vv for kk, vv in v["t"].items() if kk.split("|")[1] in ("NOVA_YCAY", "RBFOX_TGCATG", "PTBP_TCTT", "SRRM4_TGC")}
            print(f"{k:28s} n={v['n_sites']:6d}  " + "  ".join(f"{kk}:{vv:+.1f}" for kk, vv in sel.items()))


if __name__ == "__main__":
    main()
