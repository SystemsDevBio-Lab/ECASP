#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T with models trained on junction-read labels (fold 0, seeds 1-20, tag rl; chr2 never in
training): which RBPs does gradient attribution name, how stably, and is it specific to MAP2?

Targets (neuron training cell types; condition attribution by integrated gradients from the mean training condition,
64 steps, autograd; per RBP the system entry and the cell-type-minus-system entry are summed):
  T1 donor_dev    centred logit deviation of the long-exon donor (209,696,350) on the reference sequence: why the
                  donor (exon inclusion) is used more in neurons
  T2 donor_loss   usage-scale donor loss sigma(a + Dc_ref) - sigma(a_alt + Dc_alt), centred over training cell types
  T3 cryptic_gain usage-scale gain of the cryptic donor 209,696,349, centred
  (a: average part, an MLP from site features to the observed mean logit usage, fitted on fold-0 training sites)
Also the manuscript's gradient x input at the neuron condition for T2.
Per target: per-seed ranks of NOVA1 / NOVA2 by contribution (signed, and absolute), ensemble ranks, sign consistency,
half-ensemble Spearman (seeds 1-10 vs 11-20), ensemble top 10.
Null (T1 and T2): 300 random fold-0 held-out alternative donors, same computation with the 20-model ensemble (T2 with an
intron +1 G>T at each donor): how often NOVA1 or NOVA2 is the ensemble's top contributor, overall and among donors
predicted neuron-high like MAP2; MAP2's NOVA share of the attribution versus the null.
Usage: python explain_map2_rl.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN, EPS  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

OUT = R2 / "explain/map2_rl"
CHROM, VPOS, DONOR, CRYPTIC = "chr2", 209696351, 209696350, 209696349
SEEDS = list(range(1, 21))


def ig_rows(head, avg, fr, fa, X, base, train_ct, rows, target, steps=64):
    """IG of target(D) over the condition; returns [n_rbp*2] attribution averaged over the given cell-type rows."""
    tr = torch.as_tensor(train_ct, device=X.device)
    tot = torch.zeros_like(X)
    for a in (np.arange(steps) + 0.5) / steps:
        Xi = (base + float(a) * (X - base)).detach().requires_grad_(True)
        y = target(head, avg, fr, fa, Xi, tr)  # [C]
        y[rows].sum().backward()
        tot += Xi.grad / steps
    return ((X - base) * tot).detach().cpu().numpy()[rows.cpu().numpy()].sum(0) / len(rows)



def cen(D, tr):
    return D - D[:, tr].mean(1, keepdim=True)


def t_dev(head, avg, fr, fa, X, tr):
    return cen(head(fr, X), tr)[0]


def t_loss(head, avg, fr, fa, X, tr):
    ur = torch.sigmoid(avg(fr)[:, 0:1] + cen(head(fr, X), tr)); ua = torch.sigmoid(avg(fa)[:, 0:1] + cen(head(fa, X), tr))
    d = (ur - ua)[0]
    return d - d[tr].mean()


def t_gain(head, avg, fr, fa, X, tr):
    ur = torch.sigmoid(avg(fr)[:, 0:1] + cen(head(fr, X), tr)); ua = torch.sigmoid(avg(fa)[:, 0:1] + cen(head(fa, X), tr))
    d = (ua - ur)[0]
    return d - d[tr].mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--n-null", type=int, default=300)
    ap.add_argument("--kind", default="rl", choices=["rl", "rlbinom"], help="rl: round2_train.py models (712-d condition); rlbinom: round2_rl_train.py models (356-d condition)")
    ap.add_argument("--tag", default="", help="run tag of rlbinom models, e.g. _sysgtex"); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.manual_seed(0); rng = np.random.default_rng(11)
    sites, ct, R, N, Rc, Nc, F, X_np, sys_idx, n_sys = load(labels="usage_reads")
    train_ct = ~ct.held_out.values; n = len(ct)
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    if args.kind == "rlbinom":  # offset = logit of pooled usage over training cell types
        pu = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
        offset = np.log(np.clip(pu, EPS, 1 - EPS) / (1 - np.clip(pu, EPS, 1 - EPS))); use = fit & (((N > 0) & train_ct[None]).sum(1) >= 2)
        X_np = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)["z"][:n].astype(np.float32)
    Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    for p in avg.parameters():
        p.requires_grad_(False)
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    cand = np.nonzero((sites.split.values == "train") & np.isin(sites.chrom.values, FOLDS[0]) & (sites.type.values == "donor")
                      & (covm.sum(1) >= 2) & (pooled >= EPS) & (pooled <= 1 - EPS))[0]
    null = rng.choice(cand, args.n_null, replace=False)
    g = Genome(set(FOLDS[0])); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    # windows: MAP2 donor ref/alt, cryptic ref/alt, then null donors ref/alt (+1 G>T on the transcript strand)
    W = [g.windows([CHROM], [DONOR], ["+"])[0], None, g.windows([CHROM], [CRYPTIC], ["+"])[0], None]
    W[1] = W[0].copy(); W[1][VPOS - DONOR + WIN] = 3
    W[3] = W[2].copy(); W[3][VPOS - CRYPTIC + WIN] = 3
    for i in null:
        w = g.windows([sites.chrom.values[i]], [int(sites.pos.values[i])], [sites.strand.values[i]])[0]; wa = w.copy(); wa[WIN + 1] = 3
        W += [w, wa]
    feats = []
    with torch.no_grad():
        for s in range(0, len(W), 32):
            feats.append(trunk(torch.as_tensor(np.stack(W[s:s + 32]), device=dev)).float())
    feats = torch.cat(feats)
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    i1, i2 = rbp.index("NOVA1"), rbp.index("NOVA2")
    neuron = torch.as_tensor(np.nonzero((ct.system.values == "neuron") & train_ct)[0], device=dev)
    X = torch.as_tensor(X_np, device=dev); base = X[torch.as_tensor(train_ct, device=dev)].mean(0, keepdim=True)
    tgts = {"donor_dev": t_dev, "donor_loss": t_loss, "cryptic_gain": t_gain}
    A = {k: [] for k in tgts}; A["donor_loss_gxi"] = []; null_A = {"donor_dev": [], "donor_loss": []}; null_dev = []
    for seed in SEEDS:
        head = Deviation("film", 384, X_np.shape[1], n, n_sys if args.kind == "rl" else 15, sys_idx if args.kind == "rl" else np.zeros(n, int)).to(dev)
        path = R2 / (f"runs/film_embed_fold0_seed{seed}_rl.pt" if args.kind == "rl" else f"runs/rlbinom_fold0_seed{seed}{args.tag}.pt")
        head.load_state_dict(torch.load(path, map_location=dev)); head.eval()
        for p in head.parameters():
            p.requires_grad_(False)
        fr, fa, cr, ca = feats[0:1], feats[1:2], feats[2:3], feats[3:4]
        for k, fn in tgts.items():
            a_, b_ = (cr, ca) if k == "cryptic_gain" else (fr, fa)
            v = ig_rows(head, avg, a_, b_, X, base, train_ct, neuron, fn)
            A[k].append((v[:nr] + v[nr:] if len(v) == 2 * nr else v))
        Xg = X.clone().requires_grad_(True); y = t_loss(head, avg, fr, fa, Xg, torch.as_tensor(train_ct, device=dev)); y[neuron].sum().backward()
        gx = (Xg.grad * X).detach().cpu().numpy()[neuron.cpu().numpy()].mean(0); A["donor_loss_gxi"].append((gx[:nr] + gx[nr:] if len(gx) == 2 * nr else gx))
        # null donors: closed-form-free, with fewer IG steps
        nd, nl, ndev = [], [], []
        for j in range(len(null)):
            f0, f1 = feats[4 + 2 * j:5 + 2 * j], feats[5 + 2 * j:6 + 2 * j]
            v = ig_rows(head, avg, f0, f1, X, base, train_ct, neuron, t_dev, steps=16); nd.append((v[:nr] + v[nr:] if len(v) == 2 * nr else v))
            v = ig_rows(head, avg, f0, f1, X, base, train_ct, neuron, t_loss, steps=16); nl.append((v[:nr] + v[nr:] if len(v) == 2 * nr else v))
            with torch.no_grad():
                ndev.append(float(t_dev(head, avg, f0, f1, X, torch.as_tensor(train_ct, device=dev))[neuron].mean()))
        null_A["donor_dev"].append(nd); null_A["donor_loss"].append(nl); null_dev.append(ndev)
        print("seed", seed, "done", flush=True)
    rank = lambda v, j: int((v > v[j]).sum()) + 1  # noqa: E731
    arank = lambda v, j: int((np.abs(v) > abs(v[j])).sum()) + 1  # noqa: E731
    res = {}
    for k, lst in A.items():
        M = np.array(lst); full = M.mean(0)
        res[k] = {"ensemble_rank_NOVA1": [rank(full, i1), arank(full, i1)], "ensemble_rank_NOVA2": [rank(full, i2), arank(full, i2)],
                  "ensemble_sign_NOVA1": float(np.sign(full[i1])), "ensemble_sign_NOVA2": float(np.sign(full[i2])),
                  "seeds_NOVA1_positive": int((M[:, i1] > 0).sum()), "seeds_NOVA2_positive": int((M[:, i2] > 0).sum()),
                  "per_seed_best_abs_rank_either": [min(arank(m, i1), arank(m, i2)) for m in M],
                  "per_seed_best_signed_rank_either": [min(rank(m, i1), rank(m, i2)) for m in M],
                  "half_ensemble_spearman": float(spearmanr(M[:10].mean(0), M[10:].mean(0))[0]),
                  "ensemble_top10": [(rbp[j], round(float(full[j]), 5)) for j in np.argsort(-np.abs(full))[:10]],
                  "NOVA_share_of_abs_attribution": float((abs(full[i1]) + abs(full[i2])) / np.abs(full).sum())}
        b = res[k]["per_seed_best_abs_rank_either"]
        res[k]["seeds_either_top10_abs"] = int(sum(x <= 10 for x in b)); res[k]["seeds_either_top3_abs"] = int(sum(x <= 3 for x in b))
    ndv = np.array(null_dev).mean(0)  # ensemble neuron deviation of null donors
    map2_dev = float(np.mean([0]))  # placeholder, filled below
    for k in ("donor_dev", "donor_loss"):
        Mn = np.array(null_A[k]).mean(0)  # [null, nr] ensemble attribution
        top = np.argmax(np.abs(Mn), 1)
        share = (np.abs(Mn[:, i1]) + np.abs(Mn[:, i2])) / np.abs(Mn).sum(1)
        hi = ndv >= np.quantile(ndv, 0.9)
        full = np.array(A[k]).mean(0); ms = (abs(full[i1]) + abs(full[i2])) / np.abs(full).sum()
        res[k]["null"] = {"n": int(len(Mn)), "fraction_top_is_NOVA1_or_NOVA2": float(np.isin(top, [i1, i2]).mean()),
                          "fraction_top_is_NOVA_among_neuron_high_decile": float(np.isin(top[hi], [i1, i2]).mean()),
                          "NOVA_share_null_median": float(np.median(share)), "NOVA_share_MAP2": float(ms),
                          "MAP2_share_percentile_in_null": float((share <= ms).mean()),
                          "MAP2_share_percentile_among_neuron_high_decile": float((share[hi] <= ms).mean()),
                          "null_top_rbp_counts": {r: int(c) for r, c in zip(*np.unique([rbp[t] for t in top], return_counts=True)) if c >= 5}}
    res["null_neuron_deviation"] = {"median": float(np.median(ndv)), "q90": float(np.quantile(ndv, 0.9))}
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.kind == "rl" else f"_{args.kind}{args.tag}"
    (OUT / f"map2_rl_attribution{sfx}.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(OUT / f"map2_rl_attr{sfx}.npz", **{k: np.array(v) for k, v in A.items()}, null_dev=np.array(null_A["donor_dev"]), null_loss=np.array(null_A["donor_loss"]), null_neuron_dev=np.array(null_dev), rbp=np.array(rbp))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
