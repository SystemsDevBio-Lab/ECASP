#!/usr/bin/env python3
"""Second set of non-RBP control panels, added after the first comparison showed that the RBP panel transfers better to
held-out cell types than bin-matched non-RBP panels while all panels tie on training cell types.

  twin       for each RBP, the non-RBP candidate gene (same candidate pool as explain_nonrbp_build.py) whose log CPM
             profile over the 117 training cell types correlates best with that RBP's (Pearson), without replacement;
             RBPs are processed from the most to the least variable. Tests whether an RBP can be told apart from a
             non-RBP gene with the same expression pattern over training cell types.
  <panel>_pc10   rank-10 version of a panel: z projected on its top 10 principal axes over the training cell types
             (fitted on training cell types only, applied to every row), same layout. Tests whether the held-out-cell-type
             advantage of the RBP panel survives equalizing the dimension of the panels (RBP participation ratio 7.2,
             matched panels 12-13).
Output: round2/condition/ctrl_twin.npz, ctrl_<panel>_pc10.npz; round2/explain/nonrbp_control/panels2.json.
Usage: python explain_nonrbp_build2.py
"""
import json
from pathlib import Path

import numpy as np

from explain_nonrbp_build import gtf_genes, rbp_like_names, is_rbp_like, summary_stats

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/nonrbp_control"
K = 10


def main():
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    g = np.load(R2 / "condition/gene_expression.npz", allow_pickle=True)
    train, held = e["train"], e["held_out"]
    name, gtype = gtf_genes(); rnames, rids = rbp_like_names()
    genes = g["genes"]; lc = g["log_cpm"].astype(np.float64); rbp_ids = set(e["rbp_ids"])
    cand = np.array([k for k, gid in enumerate(genes) if gid not in rbp_ids and gid in name and gid not in rids and not is_rbp_like(name[gid], rnames)])
    cand = cand[lc[train][:, cand].std(0) > 0]
    Lr = e["log_cpm"].astype(np.float64)
    A = Lr[train] - Lr[train].mean(0); B = lc[train][:, cand] - lc[train][:, cand].mean(0)
    A /= np.linalg.norm(A, axis=0) + 1e-12; B /= np.linalg.norm(B, axis=0)
    C = A.T @ B  # [356 RBPs, candidates] Pearson correlation over training cell types
    order = np.argsort(-Lr[train].std(0))
    used = np.zeros(len(cand), bool); twin = np.zeros(len(order), int); rr = np.zeros(len(order))
    for j in order:
        c = np.where(used, -np.inf, C[j]); t = int(np.argmax(c)); used[t] = True; twin[j] = t; rr[j] = C[j, t]
    cols = cand[twin]
    L = lc[:, cols]; mu, sd = L[train].mean(0), L[train].std(0); sd[sd == 0] = 1.0
    z = ((L - mu) / sd).astype(np.float32); ids = genes[cols]; names = np.array([name[i] for i in ids])
    np.savez_compressed(R2 / "condition/ctrl_twin.npz", rbp_names=names, rbp_ids=ids, conditions=e["conditions"],
                        log_cpm=L.astype(np.float32), z=z, held_out=held, train=train)
    # correlation of twin and RBP z on held-out cell types (did the pattern transfer?)
    zr = e["z"].astype(np.float64); n = int(len(held) - 15)
    he = np.nonzero(held[:n])[0]
    ho_corr = np.array([np.corrcoef(zr[he, j], z[he, j])[0, 1] for j in range(len(names))])
    rb = list(e["rbp_names"])
    rep = {"twin": dict(training_corr_median=float(np.median(rr)), training_corr_q10=float(np.quantile(rr, 0.1)),
                        training_corr_q90=float(np.quantile(rr, 0.9)),
                        held_out_corr_median=float(np.nanmedian(ho_corr)),
                        pairs={rb[j]: dict(twin=str(names[j]), training_corr=float(rr[j]), held_out_corr=float(ho_corr[j])) for j in range(len(rb))},
                        **summary_stats(z[train].astype(np.float64)))}
    print(f"twin panel: training-type correlation with its RBP median {np.median(rr):.3f} (10% {np.quantile(rr, .1):.3f}, 90% {np.quantile(rr, .9):.3f}); "
          f"held-out-type correlation median {np.nanmedian(ho_corr):.3f}; PR {rep['twin']['participation_ratio']:.2f}")
    for r in ["NOVA1", "ELAVL4", "SRRM4", "CELF4", "RBFOX3", "PTBP1", "MBNL2", "ELAVL3", "NOVA2"]:
        print(f"   {r}: twin {rep['twin']['pairs'][r]['twin']} r={rep['twin']['pairs'][r]['training_corr']:.3f} held-out r={rep['twin']['pairs'][r]['held_out_corr']:.3f}")
    for p in ["rbp", "matched1", "matched2", "matched3", "random", "twin"]:
        f = np.load(R2 / "condition" / ("rbp_expression.npz" if p == "rbp" else f"ctrl_{p}.npz"), allow_pickle=True)
        Z = f["z"].astype(np.float64)
        V = np.linalg.svd(Z[train] - Z[train].mean(0), full_matrices=False)[2][:K]
        m0 = Z[train].mean(0)
        Zk = ((Z - m0) @ V.T @ V + m0).astype(np.float32)
        kept = float(((Zk[train] - m0) ** 2).sum() / ((Z[train] - m0) ** 2).sum())
        np.savez_compressed(R2 / "condition" / f"ctrl_{p}_pc{K}.npz", rbp_names=f["rbp_names"], rbp_ids=f["rbp_ids"],
                            conditions=f["conditions"], log_cpm=f["log_cpm"], z=Zk, held_out=f["held_out"], train=f["train"])
        heldv = float(((Zk[he] - m0) ** 2).sum() / ((Z[he] - m0) ** 2).sum())
        rep[f"{p}_pc{K}"] = dict(training_variance_kept=kept, held_out_variance_kept=heldv)
        print(f"{p}_pc{K}: training-type variance kept {kept:.3f}, held-out-type variance kept {heldv:.3f}")
    (OUT / "panels2.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
