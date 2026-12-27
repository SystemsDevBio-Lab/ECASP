#!/usr/bin/env python3
"""Condition vectors for the new RBP list (user decision 2026-11-18): the 458 literature-curated RBPs of Fig. 4
(/home2/xyf/project/OpenSpliceAI/data/20260225_RBP_name2.txt) with SRRM3 replaced by NOVA2, plus the unchanged
349 developmental-system marker genes of the published condition vector (data/tissue_expression_features_scaled.csv
columns that are not in the old 404-gene RBP list). The 60 non-curated genes of the old 404 list (mostly chromatin
regulators), SON and SRRM3 are no longer inputs.

Expression recipe identical to sysscale_condition.py (paper755.npz): short-read counts summed over the cells of each
condition (145 cell types, then the 15 systems), counts per million of that condition's total, log1p.
Output: round2/condition/rbp458nova2.npz with the same keys as paper755.npz (is_rbp = in the new 458 list), and
rbp458nova2_summary.json (genes not found, overlap with paper755). Four old symbols of the 458 list are renamed (ALIAS);
DDX12P and ZRSR1 (pseudogenes) are not in the annotation and stay out.
--list user367 (user 2026-11-18, later the same day): the RBP list pasted by the user instead
(data/20261118_RBP_list_user_raw.txt, 368 lines, NOVA2 twice -> 367 unique genes; a subset of the 458 plus NOVA2), same
markers; output round2/condition/rbp367user.npz.
--list user368 (FINAL, user 2026-11-24): data/20261118_RBP_list_user_368_celf3.txt = the user list with the second NOVA2
replaced by CELF3; 368 RBPs + the same markers; output round2/condition/rbp368final.npz.
--list user368rec (user 2026-11-24): the same 368 RBPs with the marker genes recomputed on the data of record
(round2/markers/markers_record.json, 351 genes, 5 of them already in the RBP list); output round2/condition/rbp368rec.npz.
Usage: python rbp458_condition.py [--list 458swap | user367 | user368 | user368rec]
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from sysscale_condition import BASE, GTF, OUT, REPO, SR, SYSTEMS, symbol_to_id  # noqa: F401

DATA = Path("/home2/xyf/project/OpenSpliceAI/data")
# old symbols in the 458 list -> current GENCODE v32 symbols (the same four renamings seen in Supplementary Table 4)
ALIAS = {"ATP5C1": "ATP5F1C", "NUPL2": "NUP42", "DGCR14": "ESS2", "SKIV2L2": "MTREX"}


def gene_lists(which="458swap"):
    if which == "user368rec":
        # user 2026-11-24: final 368 RBPs + markers recomputed by the submitted rule (top 30 t-test genes per system)
        # on the data of record, in-system cells only (marker_recompute.py --source record)
        rbps = [l.strip() for l in open(DATA / "20261118_RBP_list_user_368_celf3.txt") if l.strip()]
        assert len(rbps) == len(set(rbps)) == 368
        union = json.load(open(BASE / "round2/markers/markers_record.json"))["union"]
        assert len(union) == 351, len(union)
        return rbps, [g for g in union if g not in set(rbps)]
    if which == "user368":
        # FINAL list (user 2026-11-24): the pasted 368-line list with the duplicate NOVA2 replaced by CELF3
        rbps = [l.strip() for l in open(DATA / "20261118_RBP_list_user_368_celf3.txt") if l.strip()]
        assert len(rbps) == len(set(rbps)) == 368 and "NOVA2" in rbps and "CELF3" in rbps, len(rbps)
    elif which == "user367":
        rbps = list(dict.fromkeys(l.strip() for l in open(DATA / "20261118_RBP_list_user_raw.txt") if l.strip()))
        assert len(rbps) == 367 and "NOVA2" in rbps, len(rbps)
    else:
        curated = [l.strip().strip('"') for l in open(DATA / "20260225_RBP_name2.txt") if l.strip()]
        assert len(curated) == 458 and "SRRM3" in curated and "NOVA2" not in curated
        rbps = [ALIAS.get(g, g) if g != "SRRM3" else "NOVA2" for g in curated]
    old404 = set(l.strip().strip('"') for l in open(DATA / "all_RBP_gene_names.txt") if l.strip())
    feats = list(pd.read_csv(REPO / "data/tissue_expression_features_scaled.csv", index_col=0).columns)
    markers = [g for g in feats if g not in old404]
    assert len(markers) == 349, len(markers)
    return rbps, markers


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", default="458swap", choices=["458swap", "user367", "user368", "user368rec"]); a_ = ap.parse_args()
    name = {"458swap": "rbp458nova2", "user367": "rbp367user", "user368": "rbp368final", "user368rec": "rbp368rec"}[a_.list]
    rbps, markers = gene_lists(a_.list)
    genes = rbps + [g for g in markers if g not in set(rbps)]
    s2i = symbol_to_id()
    a = ad.read_h5ad(SR)
    vn = pd.Index(a.var_names)
    keep, ids, missing = [], [], []
    for g in genes:
        gid = s2i.get(g)
        if gid is not None and gid in vn:
            keep.append(g); ids.append(gid)
        elif g in vn:
            keep.append(g); ids.append(g)
        else:
            missing.append(g)
    X = sp.csr_matrix(a.X); total = np.asarray(X.sum(1)).ravel()
    Xg = X[:, vn.get_indexer(ids)]
    ct = pd.read_csv(BASE / "round2/cell_types.tsv", sep="\t")
    conds = list(ct.cell_type) + [f"system:{s}" for s in SYSTEMS]
    ci = {c: i for i, c in enumerate(ct.cell_type)}; rows, cols = [], []
    for j, c in enumerate(a.obs.cell_type.astype(str).values):
        if c in ci:
            rows.append(ci[c]); cols.append(j)
    for j, s in enumerate(a.obs.developmental_system.astype(str).values):
        if s in SYSTEMS:
            rows.append(len(ct) + SYSTEMS.index(s)); cols.append(j)
    K = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(conds), X.shape[0]))
    counts = np.asarray((K @ Xg).todense(), np.float64); lib = K @ total
    log_cpm = np.log1p(counts / lib[:, None] * 1e6)
    train = np.zeros(len(conds), bool); train[:len(ct)] = ~ct.held_out.values
    mu, sd = log_cpm[train].mean(0), log_cpm[train].std(0); sd[sd == 0] = 1.0
    held = np.zeros(len(conds), bool); held[:len(ct)] = ct.held_out.values
    rset = set(rbps)
    np.savez_compressed(OUT / f"{name}.npz", rbp_names=np.array(keep), rbp_ids=np.array(ids), is_rbp=np.array([g in rset for g in keep]),
                        conditions=np.array(conds), log_cpm=log_cpm.astype(np.float32), z=((log_cpm - mu) / sd).astype(np.float32),
                        held_out=held, train=train)
    old = np.load(OUT / "paper755.npz", allow_pickle=True); on = list(old["rbp_names"])
    common = [g for g in keep if g in on]
    same = float(np.max(np.abs(log_cpm[:, [keep.index(g) for g in common]] - old["log_cpm"][:, [on.index(g) for g in common]])))
    summ = dict(genes_requested=len(genes), genes_kept=len(keep), missing=missing, rbps_kept=int(sum(g in rset for g in keep)),
                markers_kept=int(sum(g not in rset for g in keep)), added_vs_paper755=len(set(keep) - set(on)),
                removed_vs_paper755=sorted(set(on) - set(keep)), max_abs_diff_shared_genes_vs_paper755=same,
                zero_expression_genes=[g for g, c in zip(keep, counts.sum(0)) if c == 0])
    (OUT / f"{name}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
