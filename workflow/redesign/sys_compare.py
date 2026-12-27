#!/usr/bin/env python3
"""Compare sys_train.py configurations (runs of sys_sweep.py) on the folds' held-out chromosomes.

Per configuration and fold, the seed ensemble (mean of the seeds' uncentred deviations) is scored:
  standard   deviation correlation (centred clipped logits, pairs >= MIN junction reads, centring over the covered
             systems), all sites, alternative sites (pooled usage 0.02-0.98, the claim-bearing band of evidence 42), minor sites (pooled usage < 0.2) and paired minor sites (minor sites with a stronger
             observed same-type site within 50 nt, feat_neighbour.py); held-out binomial log-likelihood gain over the
             pooled usage (x1000 nats per read, alternative sites)
  loso       leave-one-system-out: column k comes from the runs that held out system k (their prediction for k minus
             the mean of their predictions for the 14 training systems); observed = clipped logit of k minus the mean
             over the covered training systems (sysscale_eval.py)
Reported: mean over folds, folds where the configuration beats the reference, and the pooled (all folds) difference
from the reference with a 95% interval (--ci) from 1,000 bootstrap draws over genes. --ll-boot B adds an interval for
the likelihood gain and its difference from the reference: B draws of the seeds with replacement (per fold,
independently per configuration), ensemble of the drawn seeds, fold mean.
Usage: python sys_compare.py --ref base --configs base offset lr1e-3 [--min 150] [--loso] [--seeds 1 2 3] [--ci 95] [--ll-boot 500]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sys_train import SYS, OUT, R2, EPS, lg, ll_gain  # noqa: E402

sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); GENE = pd.factorize(sites.gene)[0]
z = np.load(R2 / "usage_reads/counts.npz")
R, N = z["site_reads"][145:160].T.astype(np.float64), z["span_reads"][145:160].T.astype(np.float64)
POOLED = R.sum(1) / np.maximum(N.sum(1), 1)
NB = pd.read_csv(R2 / "features/nb50_meta.tsv", sep="\t").nb_site_index.values
PAIRED = (POOLED < 0.2) & (NB >= 0) & (POOLED[np.maximum(NB, 0)] > POOLED)  # minor sites with a stronger observed neighbour within 50 nt
ALTB = (POOLED >= EPS) & (POOLED <= 1 - EPS)  # alternative sites: the band with scoreable deviations (evidence 42)


KEYS = ("all", "alt", "minor", "paired", "loso", "loso_alt")


def find(name, fold, seed, ho=""):
    hits = sorted(OUT.glob(f"*_fold{fold}_seed{seed}" + (f"_ho{ho.replace(' ', '')}" if ho else "") + f"_{name}.json"))
    return hits[0].with_suffix("") if hits else None


def ensemble(name, fold, seeds, ho=""):
    ps = [find(name, fold, s, ho) for s in seeds]; ps = [p for p in ps if p is not None]
    if not ps:
        return None, None
    idx = np.load(f"{ps[0]}_idx.npy")
    return idx, np.mean([np.load(f"{p}_pred.npy").astype(np.float64) for p in ps], 0)


def std_pairs(idx, D, MIN, rows=None):
    Rr, Nn = R[idx], N[idx]; L = lg(Rr, Nn); cov = Nn >= MIN; ok = cov.sum(1) >= 2
    if rows is not None:
        ok &= rows
    with np.errstate(all="ignore"):
        om = np.nanmean(np.where(cov, L, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(cov, D, np.nan), 1, keepdims=True)
    sel = cov & ok[:, None]; si = np.nonzero(sel)
    return idx[si[0]], (L - om)[sel], (D - pm)[sel]


def loso_pairs(idx, cols, MIN, rows=None):
    """cols[k] = (idx, D) of the runs that held out system k; rows: optional site mask."""
    Rr, Nn = R[idx], N[idx]; L = lg(Rr, Nn); cov = Nn >= MIN
    out_s, out_o, out_p = [], [], []
    for k in range(15):
        ik, Dk = cols[k]; assert np.array_equal(ik, idx)
        tr = np.ones(15, bool); tr[k] = False
        covt = cov & tr[None]; ok = (covt.sum(1) >= 2) & cov[:, k]
        if rows is not None:
            ok &= rows
        with np.errstate(all="ignore"):
            om = np.nanmean(np.where(covt, L, np.nan), 1)
        pk = Dk[:, k] - Dk[:, tr].mean(1)
        out_s.append(idx[ok]); out_o.append((L[:, k] - om)[ok]); out_p.append(pk[ok])
    return np.concatenate(out_s), np.concatenate(out_o), np.concatenate(out_p)


def corr(o, p):
    return float(np.corrcoef(o, p)[0, 1]) if len(o) > 2 else None


def boot_diff(s, o, pa, pb, n=1000, seed=0, ci=95.0):
    """ci% interval of corr(o, pa) - corr(o, pb) over bootstrap draws of genes (pairs pooled)."""
    g = GENE[s]; ug, gi = np.unique(g, return_inverse=True); G = len(ug)
    def mom(x, y):
        return np.stack([np.bincount(gi, w, G) for w in (np.ones_like(x), x, y, x * x, y * y, x * y)])
    Ma, Mb = mom(o, pa), mom(o, pb); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        def c(M):
            n_, sx, sy, sxx, syy, sxy = M @ w
            return (sxy - sx * sy / n_) / np.sqrt((sxx - sx * sx / n_) * (syy - sy * sy / n_))
        out.append(c(Ma) - c(Mb))
    return [float(np.percentile(out, (100 - ci) / 2)), float(np.percentile(out, 100 - (100 - ci) / 2))]


def ll_boot(names, folds, seeds, B, ci, seed=0):
    """Seed-resampled likelihood gain (fold mean) per configuration: {name: array [B]}."""
    rng = np.random.default_rng(seed); one = np.ones(15, bool); data = {}
    for nm in names:
        data[nm] = []
        for f in folds:
            ps = [find(nm, f, s) for s in seeds]; ps = [p for p in ps if p is not None]
            if not ps:
                continue
            idx = np.load(f"{ps[0]}_idx.npy"); P = np.stack([np.load(f"{p}_pred.npy").astype(np.float32) for p in ps])
            alt = (POOLED[idx] >= EPS) & (POOLED[idx] <= 1 - EPS) & ((N[idx] > 0).sum(1) >= 2)
            pc = np.clip(POOLED[idx][alt], EPS, 1 - EPS)
            data[nm].append((R[idx][alt], N[idx][alt], P[:, alt], np.log(pc / (1 - pc))))
    draws = {nm: np.array([np.mean([ll_gain(Rr, Nn, P[rng.integers(0, len(P), len(P))].mean(0).astype(np.float64), off, one, one)
                                    for Rr, Nn, P, off in data[nm]]) for _ in range(B)]) for nm in names}
    return draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--min", type=int, default=150); ap.add_argument("--loso", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3]); ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=""); ap.add_argument("--ci", type=float, default=95.0)
    ap.add_argument("--ll-boot", type=int, default=0, help="seed-resampling draws for the likelihood gain interval")
    ap.add_argument("--triples", action="store_true", help="mirror diagnostic on natural minor/major pairs (explain/inherit/minor_triples.npy)")
    args = ap.parse_args()
    names = [args.ref] + [c for c in args.configs if c != args.ref]
    res = {}
    pooled_pairs = {}
    for nm in names:
        r = {"folds": {}}
        S = {k: [] for k in KEYS}
        for f in args.folds:
            idx, D = ensemble(nm, f, args.seeds)
            if idx is None:
                continue
            fr = {}
            for key, rows in (("all", None), ("alt", ALTB[idx]), ("minor", POOLED[idx] < 0.2), ("paired", PAIRED[idx])):
                s, o, p = std_pairs(idx, D, args.min, rows); fr[key] = corr(o, p); S[key].append((s, o, p))
            alt = (POOLED[idx] >= EPS) & (POOLED[idx] <= 1 - EPS) & ((N[idx] > 0).sum(1) >= 2)
            off = np.log(np.clip(POOLED[idx], EPS, 1 - EPS) / (1 - np.clip(POOLED[idx], EPS, 1 - EPS)))
            fr["ll_gain"] = ll_gain(R[idx][alt], N[idx][alt], D[alt], off[alt], np.ones(15, bool), np.ones(15, bool))
            if args.loso:
                cols = [ensemble(nm, f, args.seeds, ho) for ho in SYS]
                if all(c[0] is not None for c in cols):
                    s, o, p = loso_pairs(idx, cols, args.min); fr["loso"] = corr(o, p); S["loso"].append((s, o, p))
                    s, o, p = loso_pairs(idx, cols, args.min, ALTB[idx]); fr["loso_alt"] = corr(o, p); S["loso_alt"].append((s, o, p))
            r["folds"][f] = fr
        for key in S:
            if S[key]:
                s = np.concatenate([x[0] for x in S[key]]); o = np.concatenate([x[1] for x in S[key]]); p = np.concatenate([x[2] for x in S[key]])
                pooled_pairs[(nm, key)] = (s, o, p); r[f"{key}_pooled"] = corr(o, p)
                r[f"{key}_fold_mean"] = float(np.mean([v[key] for v in r["folds"].values() if v.get(key) is not None]))
        r["ll_gain_fold_mean"] = float(np.mean([v["ll_gain"] for v in r["folds"].values()])) if r["folds"] else None
        res[nm] = r
    for nm in names[1:]:
        for key in KEYS:
            a, b = pooled_pairs.get((nm, key)), pooled_pairs.get((args.ref, key))
            if a is None or b is None:
                continue
            assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1])
            res[nm][f"{key}_diff_vs_ref"] = corr(a[1], a[2]) - corr(b[1], b[2])
            res[nm][f"{key}_diff_ci"] = boot_diff(a[0], a[1], a[2], b[2], ci=args.ci)
            fa, fb = res[nm]["folds"], res[args.ref]["folds"]
            res[nm][f"{key}_folds_better"] = int(sum(fa[f][key] > fb[f][key] for f in fa if f in fb and fa[f].get(key) is not None))
    if args.ll_boot:
        lo, hi = (100 - args.ci) / 2, 100 - (100 - args.ci) / 2
        dr = ll_boot(names, args.folds, args.seeds, args.ll_boot, args.ci)
        for nm in names:
            res[nm]["ll_gain_seed_ci"] = [float(np.percentile(dr[nm], lo)), float(np.percentile(dr[nm], hi))]
            msg = f"{nm}: likelihood gain {res[nm]['ll_gain_fold_mean']:+.4f}, seed-resampled {args.ci:g}% [{res[nm]['ll_gain_seed_ci'][0]:+.4f},{res[nm]['ll_gain_seed_ci'][1]:+.4f}]"
            if nm != args.ref:
                d = dr[nm] - dr[args.ref]
                res[nm]["ll_gain_diff_seed_ci"] = [float(np.percentile(d, lo)), float(np.percentile(d, hi))]
                # ensembles of drawn seeds repeat seeds and shrink less, so the draws sit below the point value; the centred
                # interval moves the draws' spread onto the point difference
                pt = res[nm]["ll_gain_fold_mean"] - res[args.ref]["ll_gain_fold_mean"]
                res[nm]["ll_gain_diff_seed_ci_centred"] = [float(pt + np.percentile(d, lo) - d.mean()), float(pt + np.percentile(d, hi) - d.mean())]
                msg += (f", difference from {args.ref} {pt:+.4f} [{res[nm]['ll_gain_diff_seed_ci'][0]:+.4f},{res[nm]['ll_gain_diff_seed_ci'][1]:+.4f}]"
                        f" (draw mean {d.mean():+.4f}; centred [{res[nm]['ll_gain_diff_seed_ci_centred'][0]:+.4f},{res[nm]['ll_gain_diff_seed_ci_centred'][1]:+.4f}])")
            print(msg, flush=True)
    if args.triples:
        TR = np.load(R2 / "explain/inherit/minor_triples.npy"); TR = TR[POOLED[TR[:, 1]] >= 0.5]
        L = lg(R, N)
        for nm in names:
            pred = {}
            for f in args.folds:
                idx, D = ensemble(nm, f, args.seeds)
                if idx is not None:
                    pred.update(zip(idx, D))
            mm, ob, pr, pM = [], [], [], []
            for m, M, P, dist in TR:
                if m not in pred or M not in pred:
                    continue
                a, b = pred[m] - pred[m].mean(), pred[M] - pred[M].mean()
                mm.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
                cov = (N[m] >= 150) & (N[M] >= 150)
                if cov.sum() >= 4:
                    c = lambda x: x[cov] - x[cov].mean()  # noqa: E731
                    ob.append(c(L[m])); pr.append(c(pred[m])); pM.append(c(pred[M]))
            ob, pr, pM = (np.concatenate(x) for x in (ob, pr, pM))
            res[nm]["triples_pred_minor_vs_pred_major_median"] = float(np.median(mm))
            res[nm]["triples_minor_pred_vs_obs"] = corr(ob, pr); res[nm]["triples_minor_obs_vs_negated_pred_major"] = corr(ob, -pM)
            print(f"{nm}: triples {len(mm)}, predicted minor vs predicted major median {res[nm]['triples_pred_minor_vs_pred_major_median']:+.3f}, "
                  f"observed minor vs predicted minor {res[nm]['triples_minor_pred_vs_obs']:+.3f}, vs negated predicted major "
                  f"{res[nm]['triples_minor_obs_vs_negated_pred_major']:+.3f} (pairs with >= 150 reads in both sites)")
    rows = []
    for nm in names:
        r = res[nm]
        rows.append([nm] + [None if r.get(k) is None else round(r[k], 4) for k in [f"{k_}_fold_mean" for k_ in KEYS] + ["ll_gain_fold_mean"]] +
                    [None if r.get(f"{k}_diff_vs_ref") is None else f"{r[f'{k}_diff_vs_ref']:+.4f} [{r[f'{k}_diff_ci'][0]:+.4f},{r[f'{k}_diff_ci'][1]:+.4f}] {r[f'{k}_folds_better']}/{len(args.folds)}"
                     for k in KEYS])
    df = pd.DataFrame(rows, columns=["config"] + list(KEYS) + ["ll_gain"] + [f"{k}_vs_ref" for k in KEYS])
    print(f"MIN {args.min}, reference {args.ref}, interval {args.ci:g}%")
    print(df.to_string(index=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
