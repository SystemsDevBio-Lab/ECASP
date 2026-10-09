#!/usr/bin/env python3
"""Independent rescoring of the non-RBP control runs from their saved predictions (_pred.npy, _idx.npy), not from the
run JSONs: centred-deviation Pearson correlation (logit) for training and held-out cell types, per run; paired RBP minus
panel differences; fold-0 20-seed comparison of RBP and twin; and a weight check that the _ctrl_rbp runs equal the _v2
runs. Output: round2/explain/verify/verify_nonrbp_control_acc.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/verify"


def main():
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    R, N = z["site_reads"][:n].T.astype(np.float64), z["span_reads"][:n].T.astype(np.float64)
    held = ct.held_out.values.astype(bool); tr = ~held
    U = np.clip(R / np.maximum(N, 1), 0.02, 0.98); L = np.log(U / (1 - U))
    cov = N >= 150; covt = cov & tr[None]; ok = covt.sum(1) >= 2

    def score(name):
        idx = np.load(R2 / f"runs/{name}_idx.npy"); P = np.load(R2 / f"runs/{name}_pred.npy").astype(np.float64)
        c, ct_, o = cov[idx], covt[idx], ok[idx]; Li = L[idx]
        w = ct_ / np.maximum(ct_.sum(1, keepdims=True), 1)
        obs = Li - (Li * w).sum(1, keepdims=True); pr = P - (P * w).sum(1, keepdims=True)
        r = {}
        for nm, cols in (("train", tr), ("held", held)):
            s = c & cols[None] & o[:, None]
            r[nm] = float(np.corrcoef(obs[s], pr[s])[0, 1])
        return r

    def name(p, f, s):
        d = p if p in ("identity", "offset") else "film"
        return f"{d}_embed_fold{f}_seed{s}_ctrl_{p}"
    panels = ["rbp", "matched1", "matched2", "matched3", "topvar", "random", "twin", "identity", "offset", "rbp_pc10", "matched1_pc10", "twin_pc10"]
    S = {(p, f, s): score(name(p, f, s)) for p in panels for f in range(5) for s in (1, 2)}
    res = {"mean": {}, "paired_rbp_minus": {}, "json_max_abs_diff": 0.0}
    for (p, f, s), v in S.items():
        j = json.load(open(R2 / f"runs/{name(p, f, s)}.json"))
        res["json_max_abs_diff"] = max(res["json_max_abs_diff"], abs(j["training_cell_types"]["corr"] - v["train"]), abs(j["held_out_cell_types"]["corr"] - v["held"]))
    for k in ("train", "held"):
        for p in panels:
            v = np.array([S[(p, f, s)][k] for f in range(5) for s in (1, 2)])
            res["mean"][f"{p}|{k}"] = float(v.mean())
            if p != "rbp":
                r = np.array([S[("rbp", f, s)][k] for f in range(5) for s in (1, 2)]); d = r - v
                res["paired_rbp_minus"][f"{p}|{k}"] = dict(mean=float(d.mean()), favour=int((d > 0).sum()), sign_p=float(binomtest(int((d > 0).sum()), 10).pvalue))
    # fold 0, 20 seeds, RBP vs twin (and matched1-3)
    f0 = {}
    for p in ("rbp", "twin", "matched1", "matched2", "matched3", "random", "topvar"):
        f0[p] = [score(name(p, 0, s))["held"] for s in range(1, 21)]
    res["fold0_20seed_held"] = {p: float(np.mean(v)) for p, v in f0.items()}
    res["fold0_20seed_held_favour_rbp"] = {p: int((np.array(f0["rbp"]) > np.array(v)).sum()) for p, v in f0.items() if p != "rbp"}
    # bit identity of the _ctrl_rbp and _v2 runs
    diffs = []
    for f, s in [(0, 1), (0, 2), (0, 3), (0, 7), (0, 20), (1, 1), (3, 2)]:
        a = torch.load(R2 / f"runs/film_embed_fold{f}_seed{s}_ctrl_rbp.pt", map_location="cpu")
        b = torch.load(R2 / f"runs/film_embed_fold{f}_seed{s}_v2.pt", map_location="cpu")
        diffs.append(max(float((a[k].float() - b[k].float()).abs().max()) for k in a))
    res["ctrl_rbp_vs_v2_weight_max_abs_diff"] = diffs
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_nonrbp_control_acc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
