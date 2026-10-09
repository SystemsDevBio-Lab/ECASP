#!/usr/bin/env python3
"""How far do the fold-0 FiLM deviation parts (v2, seeds 1-20) move from their random initialization?

Each training run starts from torch.manual_seed(seed), so the untrained model is rebuilt exactly. On the fold-0 held-out
sites (main-metric definition: all held-out sites with >= 2 covered training cell types; and the alternative-site
subset used for attributions), compare centred predicted deviations of the trained model, the untrained model, and
their difference (what training added): correlation with the observed centred deviations over (site, training cell
type) pairs with >= 150 reads, correlation between trained and untrained predictions, and the same for 20-model
averages. Output: R2/explain/modules/init_prediction.json
Usage: python explain_modules_initpred.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, R2, MIN_EVAL, EPS, Deviation  # noqa: E402
from attrib_lib import standardized_features, load_film  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    train = ~ct.held_out.values
    idx = np.load(R2 / "runs/film_embed_fold0_seed1_v2_idx.npy")
    covt = (N[idx] >= MIN_EVAL) & train[None]
    pooled = (R[idx] * train[None]).sum(1) / np.maximum((N[idx] * train[None]).sum(1), 1)
    ok = covt.sum(1) >= 2; alt = ok & (pooled >= EPS) & (pooled <= 1 - EPS)
    L = logit_u(R[idx], N[idx])
    with np.errstate(all="ignore"):
        obs = L - np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True)
    Fs = torch.as_tensor(standardized_features(F, sites, 0)[idx], device=dev); X = torch.as_tensor(X_cond, device=dev)

    def centred(D):
        with np.errstate(all="ignore"):
            return D - np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)

    def pred(m):
        with torch.no_grad():
            return np.concatenate([m(Fs[s:s + 4096], X).cpu().numpy() for s in range(0, len(idx), 4096)]).astype(np.float64)
    Ptr, Pin = [], []
    for seed in range(1, 21):
        Ptr.append(centred(pred(load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], len(ct), n_sys, sys_idx, dev))))
        torch.manual_seed(seed)
        Pin.append(centred(pred(Deviation("film", 384, X_cond.shape[1], len(ct), n_sys, sys_idx).to(dev).eval())))
    Ptr, Pin = np.array(Ptr), np.array(Pin)
    res = {}
    for name, rows in (("all_heldout_sites", ok), ("alternative_sites", alt)):
        sel = covt & rows[:, None]
        c = lambda a, b: float(np.corrcoef(a[sel], b[sel])[0, 1])  # noqa: E731
        r = {"pairs": int(sel.sum()),
             "obs_vs_trained_single_mean": float(np.mean([c(obs, p) for p in Ptr])),
             "obs_vs_untrained_single_mean": float(np.mean([c(obs, p) for p in Pin])),
             "obs_vs_learned_change_single_mean": float(np.mean([c(obs, p - q) for p, q in zip(Ptr, Pin)])),
             "trained_vs_untrained_same_seed_mean": float(np.mean([c(p, q) for p, q in zip(Ptr, Pin)])),
             "trained_vs_trained_other_seed_mean": float(np.mean([c(Ptr[i], Ptr[j]) for i in range(20) for j in range(i + 1, 20)])),
             "learned_change_vs_other_seed_mean": float(np.mean([c(Ptr[i] - Pin[i], Ptr[j] - Pin[j]) for i in range(20) for j in range(i + 1, 20)])),
             "obs_vs_trained_ensemble20": c(obs, Ptr.mean(0)), "obs_vs_untrained_ensemble20": c(obs, Pin.mean(0)),
             "obs_vs_learned_change_ensemble20": c(obs, (Ptr - Pin).mean(0)),
             "sd_trained": float(np.mean([p[sel].std() for p in Ptr])), "sd_untrained": float(np.mean([p[sel].std() for p in Pin])),
             "sd_learned_change": float(np.mean([(p - q)[sel].std() for p, q in zip(Ptr, Pin)]))}
        res[name] = r
    (R2 / "explain/modules/init_prediction.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
