#!/usr/bin/env python3
"""Accuracy of the FiLM deviation part with RBP versus non-RBP condition panels (runs from explain_nonrbp_run.py).

1. Per run (fold 0-4, seeds 1-2): correlation of observed and predicted centred deviations (logit and usage scale), all
   sites and sites in high-DTU genes, training and held-out cell types (as written by round2_train.py).
2. Paired differences RBP minus each panel (same fold, same seed): mean, min, max, number of the 10 pairs favouring RBPs,
   sign-test and paired t-test p-values. Noise reference: |seed 1 - seed 2| within a panel and fold.
3. Fold 0 with seeds 1-20 (main panels and twin): the same paired comparison over 20 seeds.
4. Seed-averaged predictions (per fold, seeds 1-2 averaged), scored like ensemble_cv.py.
5. Agreement of predictions between panels: correlation of predicted centred deviations on the evaluation pairs, for
   two panels versus two seeds of the same panel (always seed 1 against seed 2, so that no pair shares initialization
   or batch order).
6. Panels as cell-type descriptors: does the nearest training cell type of each cell type belong to the same system;
   what fraction of the held-out cell types' z (around the training mean) lies in the top-k principal subspace of the
   training cell types.
Second set (explain_nonrbp_build2.py): twin panel and rank-10 panels (<panel>_pc10), compared the same way; the rank-10
panels are also compared among themselves (rbp_pc10 minus <panel>_pc10).
Output: round2/explain/nonrbp_control/compare.json. Usage: python explain_nonrbp_compare.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel

warnings.filterwarnings("ignore")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/nonrbp_control"
PANELS = ["rbp", "matched1", "matched2", "matched3", "topvar", "random", "twin", "rbp_pc10", "matched1_pc10",
          "matched2_pc10", "matched3_pc10", "random_pc10", "twin_pc10"]
FOLD0 = ["rbp", "matched1", "matched2", "matched3", "topvar", "random", "twin"]
REFS = ["identity", "offset"]
KEYS = ["training_cell_types", "held_out_cell_types", "high_dtu_genes_training_cell_types", "high_dtu_genes_held_out_cell_types"]


def run_name(panel, fold, seed):
    d = panel if panel in REFS else "film"
    return f"{d}_embed_fold{fold}_seed{seed}_ctrl_{panel}"


def load_json(panel, fold, seed):
    f = R2 / "runs" / f"{run_name(panel, fold, seed)}.json"
    return json.load(open(f)) if f.exists() else None


def main():
    res = {"per_run": {}, "mean": {}, "per_fold": {}, "paired_rbp_minus": {}, "seed_noise": {}, "fold0_20seeds": {}}
    J = {(p, f, s): load_json(p, f, s) for p in PANELS + REFS for f in range(5) for s in range(1, 21)}
    missing = [k for k, v in J.items() if v is None and k[2] <= 2]
    print("missing main runs:", missing)
    for met in ("corr", "corr_usage_scale"):
        for k in KEYS:
            key = f"{k}|{met}"
            for p in PANELS + REFS:
                v = np.array([[J[(p, f, s)][k][met] for s in (1, 2)] for f in range(5)])  # [fold, seed]
                res["per_fold"].setdefault(key, {})[p] = v.mean(1).round(5).tolist()
                res["mean"].setdefault(key, {})[p] = float(v.mean())
                res["seed_noise"].setdefault(key, {})[p] = float(np.abs(v[:, 0] - v[:, 1]).mean())
                for refp in (["rbp", "rbp_pc10"] if p.endswith("_pc10") and p != "rbp_pc10" else ["rbp"]):
                    if p == refp:
                        continue
                    r = np.array([[J[(refp, f, s)][k][met] for s in (1, 2)] for f in range(5)])
                    d = (r - v).ravel()
                    lab = p if refp == "rbp" else f"{p}|vs_rbp_pc10"
                    res["paired_rbp_minus"].setdefault(key, {})[lab] = dict(
                        mean=float(d.mean()), min=float(d.min()), max=float(d.max()), favour_rbp=int((d > 0).sum()), n=len(d),
                        sign_test_p=float(binomtest(int((d > 0).sum()), len(d)).pvalue), paired_t_p=float(ttest_rel(r.ravel(), v.ravel()).pvalue),
                        per_fold_mean=(r - v).mean(1).round(5).tolist())
            # matched panels pooled: RBP minus the mean of the three matched panels
            r = np.array([[J[("rbp", f, s)][k][met] for s in (1, 2)] for f in range(5)])
            m = np.mean([[[J[(p, f, s)][k][met] for s in (1, 2)] for f in range(5)] for p in ("matched1", "matched2", "matched3")], 0)
            d = (r - m).ravel()
            res["paired_rbp_minus"][key]["matched_mean"] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()),
                                                                favour_rbp=int((d > 0).sum()), n=len(d), sign_test_p=float(binomtest(int((d > 0).sum()), len(d)).pvalue))
            # fold 0, seeds 1-20
            have = [s for s in range(1, 21) if all(J.get((p, 0, s)) is not None for p in FOLD0)]
            for p in FOLD0:
                v = np.array([J[(p, 0, s)][k][met] for s in have])
                ent = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), seeds=len(v))
                if p != "rbp":
                    r = np.array([J[("rbp", 0, s)][k][met] for s in have]); d = r - v
                    ent.update(rbp_minus_mean=float(d.mean()), favour_rbp=int((d > 0).sum()),
                               sign_test_p=float(binomtest(int((d > 0).sum()), len(d)).pvalue))
                res["fold0_20seeds"].setdefault(key, {})[p] = ent

    # seed-averaged predictions and agreement between panels
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / "usage/counts.npz", allow_pickle=True); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    Rr, Nn = z["site_reads"][:n].T.astype(np.float64), z["span_reads"][:n].T.astype(np.float64)
    held = ct.held_out.values.astype(bool); train = ~held
    p_ = np.clip(Rr / np.maximum(Nn, 1), .02, .98); L = np.log(p_ / (1 - p_))
    cov = Nn >= 150; covt = cov & train[None]; ok = covt.sum(1) >= 2
    obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
    off = np.nanmean(np.where((Nn >= 30) & train[None], L, np.nan), 1, keepdims=True)
    U = Rr / np.maximum(Nn, 1); obsU = U - np.nanmean(np.where(covt, U, np.nan), 1, keepdims=True)

    def centred_pred(names):
        P = np.zeros(Rr.shape); c = np.zeros(len(Rr))
        for nm in names:
            idx = np.load(R2 / "runs" / f"{nm}_idx.npy"); P[idx] += np.load(R2 / "runs" / f"{nm}_pred.npy").astype(np.float64); c[idx] += 1
        ev = c > 0; P[ev] /= c[ev][:, None]
        return P - np.nanmean(np.where(covt, P, np.nan), 1, keepdims=True), ev

    def score(P, ev):
        PU = 1 / (1 + np.exp(-(off + P))); PU = PU - np.nanmean(np.where(covt, PU, np.nan), 1, keepdims=True)
        out = {}
        for nm, cols in (("training_cell_types", train), ("held_out_cell_types", held)):
            sel = cov & cols[None] & (ok & ev)[:, None]
            out[nm] = dict(corr=float(np.corrcoef(obs[sel], P[sel])[0, 1]), corr_usage_scale=float(np.corrcoef(obsU[sel], PU[sel])[0, 1]))
        return out
    ens = {}
    for p in PANELS + REFS:
        P, ev = centred_pred([run_name(p, f, s) for f in range(5) for s in (1, 2)])
        ens[p] = score(P, ev)
    res["seed_averaged_all_folds"] = ens
    ens0 = {}
    for p in FOLD0:
        P, ev = centred_pred([run_name(p, 0, s) for s in range(1, 21)])
        ens0[p] = score(P, ev)
    res["fold0_10seed_average"] = ens0

    # agreement of predictions (same fold): seed 1 of panel A vs seed 1 of panel B; seed 1 vs seed 2 within a panel
    AG = ["rbp", "matched1", "matched2", "matched3", "topvar", "random", "twin", "identity"]
    preds = {}
    for p in AG:
        for f in range(5):
            for s in (1, 2):
                P, ev = centred_pred([run_name(p, f, s)]); preds[(p, f, s)] = (P, ev)
    agree = {}
    for nm, cols in (("training_cell_types", train), ("held_out_cell_types", held)):
        A = {}
        for f in range(5):
            ev = preds[("rbp", f, 1)][1]; sel = cov & cols[None] & (ok & ev)[:, None]
            for a in AG:
                for b in AG:
                    if a <= b:
                        pairs = [(1, 2)] if a == b else [(1, 2), (2, 1)]
                        for sa, sb in pairs:
                            A.setdefault(f"{a}|{b}", []).append(float(np.corrcoef(preds[(a, f, sa)][0][sel], preds[(b, f, sb)][0][sel])[0, 1]))
        agree[nm] = {k: float(np.mean(v)) for k, v in A.items()}
    res["prediction_agreement"] = agree
    res["per_run"] = {f"{p}|fold{f}|seed{s}": {k: J[(p, f, s)][k] for k in KEYS} for (p, f, s) in J if J[(p, f, s)] is not None and s <= 2}
    # how well does each panel describe cell-type identity? nearest training cell type (Pearson correlation of z) for
    # each held-out cell type, and leave-one-out among training cell types: is it from the same system?
    ident = {}
    sysn = ct.system.values; tr_i, he_i = np.nonzero(train)[0], np.nonzero(held)[0]
    for p in FOLD0:
        e = np.load(R2 / "condition" / ("rbp_expression.npz" if p == "rbp" else f"ctrl_{p}.npz"), allow_pickle=True)
        Z = e["z"][:n].astype(np.float64); C = np.corrcoef(Z)
        nn_held = tr_i[np.argmax(C[np.ix_(he_i, tr_i)], 1)]
        Ct = C[np.ix_(tr_i, tr_i)].copy(); np.fill_diagonal(Ct, -np.inf); nn_tr = tr_i[np.argmax(Ct, 1)]
        m0 = Z[tr_i].mean(0); V = np.linalg.svd(Z[tr_i] - m0, full_matrices=False)[2]; Dh = Z[he_i] - m0
        sub = {f"k{k}": float(((Dh @ V[:k].T) ** 2).sum() / (Dh ** 2).sum()) for k in (5, 10, 28, 116)}
        ident[p] = dict(held_out_nearest_same_system=float((sysn[nn_held] == sysn[he_i]).mean()),
                        training_loo_nearest_same_system=float((sysn[nn_tr] == sysn[tr_i]).mean()),
                        held_out_variance_in_training_subspace=sub)
    res["cell_type_identity"] = ident
    (OUT / "compare.json").write_text(json.dumps(res, indent=1))

    # printout
    for met in ("corr", "corr_usage_scale"):
        print(f"\n===== metric {met} (mean over 5 folds x 2 seeds) =====")
        for k in KEYS:
            key = f"{k}|{met}"
            print(f"-- {k}")
            for p in PANELS + REFS:
                line = f"   {p:9s} mean {res['mean'][key][p]:.4f}  per fold {res['per_fold'][key][p]}  seed noise {res['seed_noise'][key][p]:.4f}"
                if p != "rbp":
                    d = res["paired_rbp_minus"][key][p]
                    if p.endswith("_pc10") and p != "rbp_pc10":
                        d2 = res["paired_rbp_minus"][key][f"{p}|vs_rbp_pc10"]
                        line += f" | rbp_pc10-minus {d2['mean']:+.4f} favour {d2['favour_rbp']}/10"
                    line += f" | RBP-minus mean {d['mean']:+.4f} [{d['min']:+.4f},{d['max']:+.4f}] favour RBP {d['favour_rbp']}/10 sign p {d['sign_test_p']:.3f} t p {d['paired_t_p']:.3f}"
                print(line)
            d = res["paired_rbp_minus"][key]["matched_mean"]
            print(f"   RBP minus mean of matched1-3: {d['mean']:+.4f} [{d['min']:+.4f},{d['max']:+.4f}] favour RBP {d['favour_rbp']}/10")
        print(f"\n-- fold 0, seeds 1-20 ({met}): (mean, RBP minus panel, seeds favouring RBP)")
        for k in KEYS[:2]:
            key = f"{k}|{met}"
            print("  ", k, {p: (round(v["mean"], 4), round(v.get("rbp_minus_mean", 0), 4), f"{v.get('favour_rbp')}/{v['seeds']}") for p, v in res["fold0_20seeds"][key].items()})
    print("\nseed-averaged predictions (all folds, seeds 1-2):")
    for p, v in ens.items():
        print(f"   {p:9s} train logit {v['training_cell_types']['corr']:.4f} usage {v['training_cell_types']['corr_usage_scale']:.4f} | held-out logit {v['held_out_cell_types']['corr']:.4f} usage {v['held_out_cell_types']['corr_usage_scale']:.4f}")
    print("fold 0, 20-seed average:")
    for p, v in ens0.items():
        print(f"   {p:9s} train logit {v['training_cell_types']['corr']:.4f} usage {v['training_cell_types']['corr_usage_scale']:.4f} | held-out logit {v['held_out_cell_types']['corr']:.4f} usage {v['held_out_cell_types']['corr_usage_scale']:.4f}")
    print("\nnearest-cell-type system match (held-out; training leave-one-out):", json.dumps(ident))
    print("\nprediction agreement (training cell types):"); print(json.dumps({k: round(v, 3) for k, v in agree["training_cell_types"].items()}))
    print("prediction agreement (held-out cell types):"); print(json.dumps({k: round(v, 3) for k, v in agree["held_out_cell_types"].items()}))


if __name__ == "__main__":
    main()
