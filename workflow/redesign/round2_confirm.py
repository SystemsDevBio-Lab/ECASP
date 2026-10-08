#!/usr/bin/env python3
"""Round 2 test confirmation (ECASP_IMPROVEMENT_PLAN_zh.md, pass criteria and evidence item 11).

Final models were trained on all training chromosomes with seeds 1-3 (round2_train.py --fold -1). For each design the
three seeds' predicted deviations on the test-chromosome sites are averaged. Main metric: correlation between
predicted and observed deviations over (site, cell type) pairs with >= 150 spanning reads, observed deviation = clipped
logit usage minus its mean over the covered training cell types at the site. Differences FiLM minus the per-cell-type
offset baseline (and minus system identity) get 95% intervals from 2,000 gene-level bootstrap draws.
Usage: python round2_confirm.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
EPS, MIN_EVAL, N_BOOT = 0.02, 150, 2000
DESIGNS = ["film", "offset", "system"]


def main():
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    held = ct.held_out.values.astype(bool); train = ~held
    idx = None; D = {}
    for d in DESIGNS:
        preds = []
        for s in (1, 2, 3):
            i = np.load(R2 / f"runs/{d}_embed_fold-1_seed{s}_final_idx.npy")
            assert idx is None or np.array_equal(i, idx); idx = i
            preds.append(np.load(R2 / f"runs/{d}_embed_fold-1_seed{s}_final_pred.npy").astype(np.float64))
        D[d] = np.mean(preds, 0)
        per_seed = [json.load(open(R2 / f"runs/{d}_embed_fold-1_seed{s}_final.json")) for s in (1, 2, 3)]
        D[d + "_per_seed"] = per_seed
    Ro, No = R[idx], N[idx]
    L = np.log(np.clip(Ro / np.maximum(No, 1), EPS, 1 - EPS) / (1 - np.clip(Ro / np.maximum(No, 1), EPS, 1 - EPS)))
    cov = No >= MIN_EVAL; covt = cov & train[None]; ok = covt.sum(1) >= 2
    obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
    pred = {d: D[d] - np.nanmean(np.where(covt, D[d], np.nan), 1, keepdims=True) for d in DESIGNS}
    # high-DTU genes from training cell types (same definition as training)
    with np.errstate(all="ignore"):
        u = np.where((N >= MIN_EVAL) & train[None], R / np.maximum(N, 1), np.nan)
        rng_u = np.nanmax(u, 1) - np.nanmin(u, 1)
    hd_genes = set(sites.gene.values[np.nan_to_num(rng_u) >= 0.2])
    gene = sites.gene.values[idx]; ug, gcode = np.unique(gene, return_inverse=True)
    hd = np.isin(gene, list(hd_genes))
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(N_BOOT)]).astype(np.float64)
    out = {}
    for sub_name, rows in (("all_sites", np.ones(len(idx), bool)), ("high_dtu_genes", hd)):
        for col_name, cols in (("training_cell_types", train), ("held_out_cell_types", held)):
            sel = cov & cols[None] & (ok & rows)[:, None]
            r_i, c_i = np.nonzero(sel); g = gcode[r_i]
            a = obs[r_i, c_i]
            stats = {}
            for d in DESIGNS:
                b = pred[d][r_i, c_i]
                S = np.stack([np.bincount(g, w, len(ug)) for w in (np.ones_like(a), a, b, a * a, b * b, a * b)])  # [6, genes]
                stats[d] = S
            def corr(S, w=None):
                t = S.sum(1) if w is None else S @ w.T  # [6] or [6, boots]
                n_, sa, sb, saa, sbb, sab = t
                return (n_ * sab - sa * sb) / np.sqrt((n_ * saa - sa ** 2) * (n_ * sbb - sb ** 2))
            point = {d: float(corr(stats[d])) for d in DESIGNS}
            boot = {d: corr(stats[d], W) for d in DESIGNS}
            res = {"pairs": int(sel.sum()), "sites": int(len(np.unique(r_i))), "genes": int(len(np.unique(g))),
                   "corr_seed_average": point,
                   "film_minus_offset": {"point": point["film"] - point["offset"],
                                         "ci95": [float(np.percentile(boot["film"] - boot["offset"], q)) for q in (2.5, 97.5)]},
                   "film_minus_system": {"point": point["film"] - point["system"],
                                         "ci95": [float(np.percentile(boot["film"] - boot["system"], q)) for q in (2.5, 97.5)]}}
            key = ("" if sub_name == "all_sites" else "high_dtu_genes_") + col_name
            res["per_seed_corr"] = {d: [r[key]["corr"] for r in D[d + "_per_seed"]] for d in DESIGNS}
            out[f"{sub_name}/{col_name}"] = res
    (R2 / "test_confirmation.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"== {k}: {v['pairs']} pairs, {v['sites']} sites, {v['genes']} genes")
        print("   seed-average corr:", {d: round(x, 4) for d, x in v["corr_seed_average"].items()})
        print("   per-seed corr:", {d: [round(x, 4) for x in xs] for d, xs in v["per_seed_corr"].items()})
        for c in ("film_minus_offset", "film_minus_system"):
            print(f"   {c}: {v[c]['point']:+.4f}  95% CI [{v[c]['ci95'][0]:+.4f}, {v[c]['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
