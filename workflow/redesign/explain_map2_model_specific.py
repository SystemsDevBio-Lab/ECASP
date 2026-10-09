#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T, part 4: does any RBP or co-expression module stand out for MAP2 relative to random sites,
reproducibly across independent half-ensembles? Reads null_per_model.npz of explain_map2_model_null.py.

For each MAP2 target and method (ig_ct, man_sys; fold-0 models), the attribution profile of each half-ensemble (seeds
1-10, seeds 11-20) is sign-aligned by the full-ensemble sign of the target and normalized by its total absolute
attribution; the same is done for the null (random held-out alternative donors for the deviation targets, random
site-pair differences for the variant-type targets). Per unit (RBP or module), MAP2's percentile among null profiles is
computed in each half. A unit "stands out" in a half if MAP2 is above the 99.5th or below the 0.5th percentile; it
"replicates" if it stands out in the same direction in both halves. Calibration: the same count for 300 null sites
treated as pseudo-MAP2 (their own profile compared with the null), and for the 150 null units whose |target value| is
closest to MAP2's (size-matched calibration). Also NOVA1's and NOVA2's percentiles in each half.
Output: R2/explain/map2_model/specific.json
Usage: python explain_map2_model_specific.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import R2  # noqa: E402

OUT = R2 / "explain/map2_model"
NR = 356
LEVELS = ("rbp", "modules80", "modules20", "modules5")


def main():
    d = np.load(OUT / "null_per_model.npz", allow_pickle=True)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); train = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = [str(x) for x in e["rbp_names"]]
    Z = e["z"][:len(ct)][train].astype(np.float64)
    Lk = linkage(Z.T, "ward"); mods = {k: fcluster(Lk, k, "maxclust") - 1 for k in (80, 20, 5)}
    targets = [str(t) for t in d["map2_targets"]]
    iN1, iN2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    h1, h2 = np.arange(10), np.arange(10, 20)
    rng = np.random.default_rng(1)

    def to_level(A, lv):
        if lv == "rbp":
            return A
        k = int(lv[7:]); return np.stack([A[..., mods[k] == c].sum(-1) for c in range(k)], -1)

    def profiles(A, sign):
        """A [models, n, units] -> half profiles [2, n, units], sign-aligned with the full-ensemble sign"""
        out = []
        for h in (h1, h2):
            p = A[h].mean(0) * sign[:, None]
            out.append(p / (np.abs(p).sum(1, keepdims=True) + 1e-300))
        return np.stack(out)

    def flags(P_null, p):
        """P_null [n, units], p [units] -> +1/-1/0 per unit, and percentiles"""
        pct = (P_null < p[None]).mean(0)
        return np.where(pct > 0.995, 1, np.where(pct < 0.005, -1, 0)), pct

    res = {}
    for m in ("ig_ct", "man_sys"):
        res[m] = {}
        Ar_sites, Ar_pairs, Am = d[f"{m}_rbp"].astype(np.float64), d[f"{m}_pair_rbp"].astype(np.float64), d[f"map2_{m}_rbp"]
        for ti, t in enumerate(targets):
            Anull = Ar_pairs if t.startswith(("dchg", "gain", "loss")) else Ar_sites
            res[m][t] = {}
            for lv in LEVELS:
                Nl = to_level(Anull, lv); Ml = to_level(Am[:, ti:ti + 1], lv)  # [20, n, u], [20, 1, u]
                sn = np.sign(Nl.mean(0).sum(1)); sm = np.sign(Ml.mean(0).sum(1))
                PN = profiles(Nl, sn); PM = profiles(Ml, sm)[:, 0]
                f1, p1 = flags(PN[0], PM[0]); f2, p2 = flags(PN[1], PM[1])
                rep = np.nonzero((f1 == f2) & (f1 != 0))[0]
                # calibration with pseudo-MAP2 null units
                cal_rep, cal_any = [], []
                for j in rng.choice(PN.shape[1], 300, replace=False):
                    keep = np.ones(PN.shape[1], bool); keep[j] = False
                    g1, _ = flags(PN[0][keep], PN[0][j]); g2, _ = flags(PN[1][keep], PN[1][j])
                    cal_rep.append(int(((g1 == g2) & (g1 != 0)).sum())); cal_any.append(int((g1 != 0).sum()))
                cal_rep = np.array(cal_rep)
                # matched calibration: the 150 null units whose |target value| is closest to MAP2's
                vnull = np.abs((d["ig_ct_pair_rbp"] if Anull is Ar_pairs else d["ig_ct_rbp"]).astype(np.float64).mean(0).sum(-1))
                vmap = abs(float(d["map2_ig_ct_rbp"][:, ti].mean(0).sum()))
                mat_rep = []
                for j in np.argsort(np.abs(vnull - vmap))[:150]:
                    keep = np.ones(PN.shape[1], bool); keep[j] = False
                    g1, _ = flags(PN[0][keep], PN[0][j]); g2, _ = flags(PN[1][keep], PN[1][j])
                    mat_rep.append(int(((g1 == g2) & (g1 != 0)).sum()))
                mat_rep = np.array(mat_rep)
                if lv == "rbp":
                    names = rbp
                else:
                    k = int(lv[7:]); names = [f"m{c}(" + ",".join(rbp[j] for j in np.nonzero(mods[k] == c)[0][:5]) + f";n={(mods[k] == c).sum()})" for c in range(k)]
                r = {"n_units": int(PN.shape[2]), "map2_flagged_half1": int((f1 != 0).sum()), "map2_flagged_half2": int((f2 != 0).sum()),
                     "map2_replicated": [(names[j], int(f1[j])) for j in rep], "map2_n_replicated": int(len(rep)),
                     "pseudo_map2_n_replicated_median": float(np.median(cal_rep)), "pseudo_map2_n_replicated_p90": float(np.percentile(cal_rep, 90)),
                     "map2_n_replicated_percentile": float((cal_rep < len(rep)).mean()), "pseudo_map2_flagged_half1_median": float(np.median(cal_any)),
                     "matched_pseudo_map2_n_replicated_median": float(np.median(mat_rep)), "matched_pseudo_map2_n_replicated_p90": float(np.percentile(mat_rep, 90)),
                     "map2_n_replicated_percentile_matched": float((mat_rep < len(rep)).mean()), "map2_abs_value": vmap,
                     "percentile_halves_corr": float(np.corrcoef(p1, p2)[0, 1])}
                if lv == "rbp":
                    r["nova1_percentile_halves"] = [float(p1[iN1]), float(p2[iN1])]
                    r["nova2_percentile_halves"] = [float(p1[iN2]), float(p2[iN2])]
                else:
                    k = int(lv[7:]); c = mods[k][iN1]
                    r["nova1_module_percentile_halves"] = [float(p1[c]), float(p2[c])]
                res[m][t][lv] = r
    (OUT / "specific.json").write_text(json.dumps(res, indent=1))
    for m in res:
        for t in res[m]:
            for lv, r in res[m][t].items():
                extra = r.get("nova1_percentile_halves", r.get("nova1_module_percentile_halves"))
                print(f"{m:7s} {t:12s} {lv:9s} flagged h1/h2 {r['map2_flagged_half1']:2d}/{r['map2_flagged_half2']:2d} replicated {r['map2_n_replicated']} "
                      f"(pseudo median {r['pseudo_map2_n_replicated_median']}, p90 {r['pseudo_map2_n_replicated_p90']}, pct {r['map2_n_replicated_percentile']:.2f}; size-matched median {r['matched_pseudo_map2_n_replicated_median']}, p90 {r['matched_pseudo_map2_n_replicated_p90']}, pct {r['map2_n_replicated_percentile_matched']:.2f}) "
                      f"pct-halves corr {r['percentile_halves_corr']:+.2f} NOVA1 {np.round(extra, 3).tolist()} {r['map2_replicated'][:6]}")


if __name__ == "__main__":
    main()
