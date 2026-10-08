#!/usr/bin/env python3
"""Second test-chromosome confirmation (ECASP_IMPROVEMENT_PLAN_zh.md, evidence item 15).

Final models (tag final2, seeds 1-3, trained on all training chromosomes): FiLM, the per-cell-type offset baseline,
system identity and cell-type identity. Per design the three seeds' predicted deviations are averaged.
Metrics on the test chromosomes, pairs with >= 150 spanning reads:
  logit scale: observed clipped logit usage minus its mean over covered training cell types, against the predicted
               deviation centred the same way;
  usage scale: observed usage minus its mean, against sigmoid(observed site mean logit + centred predicted deviation)
               minus its mean.
Differences FiLM minus each comparison get 95% intervals from 2,000 gene-level bootstrap draws.
Pattern accuracy: on strongly and reproducibly regulated test sites (>= 10 covered training cell types, usage range
>= 0.2, split-half pattern correlation >= 0.7 between random cell halves), the per-site correlation between predicted
and observed deviations across covered training cell types.
Usage: python round2_confirm2.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
EPS, MIN_EVAL, N_BOOT, TAG = 0.02, 150, 2000, "final2"
DESIGNS = ["film", "offset", "system", "identity"]


def lg(r, n):
    p = np.clip(r / np.maximum(n, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


def rowcorr(a, b, m):
    a = np.where(m, a, np.nan); b = np.where(m, b, np.nan)
    a = a - np.nanmean(a, 1, keepdims=True); b = b - np.nanmean(b, 1, keepdims=True)
    return np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))


def main():
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    R, N = z["site_reads"][:n].T, z["span_reads"][:n].T
    held = ct.held_out.values.astype(bool); train = ~held
    idx = None; D = {}; per_seed = {}
    for d in DESIGNS:
        ps = []
        for s in (1, 2, 3):
            i = np.load(R2 / f"runs/{d}_embed_fold-1_seed{s}_{TAG}_idx.npy"); assert idx is None or np.array_equal(i, idx); idx = i
            ps.append(np.load(R2 / f"runs/{d}_embed_fold-1_seed{s}_{TAG}_pred.npy").astype(np.float64))
        D[d] = np.mean(ps, 0); per_seed[d] = [json.load(open(R2 / f"runs/{d}_embed_fold-1_seed{s}_{TAG}.json")) for s in (1, 2, 3)]
    Ro, No = R[idx], N[idx]
    L = lg(Ro, No); cov = No >= MIN_EVAL; covt = cov & train[None]; ok = covt.sum(1) >= 2
    off = np.nanmean(np.where((No >= 30) & train[None], L, np.nan), 1, keepdims=True)
    centre = lambda X: X - np.nanmean(np.where(covt, X, np.nan), 1, keepdims=True)  # noqa: E731
    obs = {"logit": centre(L), "usage": centre(Ro / np.maximum(No, 1))}
    pred = {}
    for d in DESIGNS:
        Pc = centre(D[d])
        pred[("logit", d)] = Pc
        pred[("usage", d)] = centre(1 / (1 + np.exp(-(off + Pc))))
    u = np.where((N >= MIN_EVAL) & train[None], R / np.maximum(N, 1), np.nan)
    hd_genes = set(sites.gene.values[np.nan_to_num(np.nanmax(u, 1) - np.nanmin(u, 1)) >= 0.2])
    gene = sites.gene.values[idx]; ug, gcode = np.unique(gene, return_inverse=True); hd = np.isin(gene, list(hd_genes))
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(N_BOOT)]).astype(np.float64)

    def corr(S, w=None):
        t = S.sum(1) if w is None else S @ w.T
        n_, sa, sb, saa, sbb, sab = t
        return (n_ * sab - sa * sb) / np.sqrt((n_ * saa - sa ** 2) * (n_ * sbb - sb ** 2))

    out = {}
    for scale in ("logit", "usage"):
        for sub, rows in (("all_sites", np.ones(len(idx), bool)), ("high_dtu_genes", hd)):
            for col, cols in (("training_cell_types", train), ("held_out_cell_types", held)):
                sel = cov & cols[None] & (ok & rows)[:, None]
                r_i, c_i = np.nonzero(sel); g = gcode[r_i]; a = obs[scale][r_i, c_i]
                stats = {d: np.stack([np.bincount(g, w, len(ug)) for w in (np.ones_like(a), a, pred[(scale, d)][r_i, c_i],
                                                                          a * a, pred[(scale, d)][r_i, c_i] ** 2, a * pred[(scale, d)][r_i, c_i])])
                         for d in DESIGNS}
                point = {d: float(corr(stats[d])) for d in DESIGNS}; boot = {d: corr(stats[d], W) for d in DESIGNS}
                res = {"pairs": int(sel.sum()), "genes": int(len(np.unique(g))), "corr": point}
                for d in DESIGNS[1:]:
                    res[f"film_minus_{d}"] = {"point": point["film"] - point[d],
                                             "ci95": [float(np.percentile(boot["film"] - boot[d], q)) for q in (2.5, 97.5)]}
                out[f"{scale}/{sub}/{col}"] = res
    # pattern accuracy on strongly regulated test sites
    h = np.load(R2 / "diag/half_counts.npz"); RA, NA, RB, NB = (h["R"][:, 0].T)[idx], (h["N"][:, 0].T)[idx], (h["R"][:, 1].T)[idx], (h["N"][:, 1].T)[idx]
    rel = rowcorr(centre(lg(RA, NA)), centre(lg(RB, NB)), covt & (NA >= 1) & (NB >= 1))
    rng_u = np.nanmax(np.where(covt, Ro / np.maximum(No, 1), np.nan), 1) - np.nanmin(np.where(covt, Ro / np.maximum(No, 1), np.nan), 1)
    strong = (covt.sum(1) >= 10) & (rng_u >= 0.2) & (rel >= 0.7)
    offpat = pred[("logit", "offset")]
    against_offset = rowcorr(obs["logit"], offpat, covt) < 0  # sites whose pattern runs against the cell-type-wide shift
    pat = {}
    for d in DESIGNS:
        r = rowcorr(obs["logit"], pred[("logit", d)], covt)
        pat[d] = {"strong_sites": int(strong.sum()), "median": float(np.median(r[strong])), "fraction_above_0.5": float(np.mean(r[strong] > 0.5)),
                  "against_offset_sites": int((strong & against_offset).sum()),
                  "median_against_offset": float(np.median(r[strong & against_offset])),
                  "fraction_positive_against_offset": float(np.mean(r[strong & against_offset] > 0))}
    out["pattern_accuracy_strong_test_sites"] = pat
    out["per_seed"] = {d: [{k: v["corr"] for k, v in r.items() if isinstance(v, dict) and "corr" in v} for r in per_seed[d]] for d in DESIGNS}
    (R2 / "test_confirmation2.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k in ("pattern_accuracy_strong_test_sites", "per_seed"):
            continue
        print(f"== {k}: {v['pairs']} pairs, {v['genes']} genes | corr", {d: round(x, 4) for d, x in v["corr"].items()})
        print("   " + " | ".join(f"film-{d}: {v[f'film_minus_{d}']['point']:+.4f} [{v[f'film_minus_{d}']['ci95'][0]:+.4f}, {v[f'film_minus_{d}']['ci95'][1]:+.4f}]" for d in DESIGNS[1:]))
    print("pattern accuracy on strongly regulated test sites:")
    for d, v in pat.items():
        print(f"   {d:9s} {json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})}")
    print("per-seed FiLM logit corr, training/held-out:", [(round(r["training_cell_types"], 4), round(r["held_out_cell_types"], 4)) for r in out["per_seed"]["film"]],
          "| offset:", [(round(r["training_cell_types"], 4), round(r["held_out_cell_types"], 4)) for r in out["per_seed"]["offset"]])


if __name__ == "__main__":
    main()
