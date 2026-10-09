#!/usr/bin/env python3
"""Independent check of the MAP2 prediction-level numbers of explain_nonrbp_map2.py, per seed (fold 0, seeds 1-20):
neuron minus other centred deviation of the cryptic donor (alternative sequence), the variant effect on it, and the
usage-scale cryptic gain by system using the average-part logits reported in map2.json (cryptic ref 0.1595, alt 1.1050)
and, separately, an average part refitted here with a different seed. Output: round2/explain/verify/verify_nonrbp_control_map2b.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS, R2, load, logit_u, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

CHROM, VPOS, ALT, CRY = "chr2", 209696351, "T", 209696349


def main():
    dev = "cuda:0"; torch.manual_seed(12345)
    sites, ct, R, N, Rc, Nc, F, _, sys_idx, n_sys = load()
    n = len(ct); train = ~ct.held_out.values.astype(bool); sysn = ct.system.values; systems = sorted(set(sysn))
    neu = sysn == "neuron"
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    off = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(off[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    g = Genome({CHROM}); wr = g.windows([CHROM], [CRY], ["+"])[0].copy(); wa = wr.copy(); wa[VPOS - CRY + WIN] = 3
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([wr, wa]), device=dev)).float(); a_mine = avg(feats)[:, 0].cpu().numpy()
    a_theirs = np.array([0.15954893827438354, 1.1050206422805786])
    out = {"avg_logits_mine": a_mine.tolist(), "avg_logits_theirs": a_theirs.tolist()}
    for p, fname in (("rbp", "rbp_expression.npz"), ("twin", "ctrl_twin.npz"), ("matched1", "ctrl_matched1.npz")):
        e = np.load(R2 / "condition" / fname, allow_pickle=True); conds = list(e["conditions"]); z = e["z"]
        xs = np.stack([z[conds.index("system:" + s)] for s in sysn]); X = torch.as_tensor(np.concatenate([xs, z[:n] - xs], 1), device=dev)
        alt_no, eff_no, gain_no_t, gain_no_m, lowest_t = [], [], [], [], 0
        for seed in range(1, 21):
            m = Deviation("film", 384, X.shape[1], n, n_sys, sys_idx).to(dev)
            m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", map_location=dev)); m.eval()
            with torch.no_grad():
                D = m(feats, X).double().cpu().numpy()
            Dc = D - D[:, train].mean(1, keepdims=True)
            alt_no.append(Dc[1, neu].mean() - Dc[1, ~neu].mean())
            eff = Dc[1] - Dc[0]; eff_no.append(eff[neu].mean() - eff[~neu].mean())
            for a, lst in ((a_theirs, gain_no_t), (a_mine, gain_no_m)):
                U = 1 / (1 + np.exp(-(a[:, None] + Dc))); gain = U[1] - U[0]
                gs = {s: gain[sysn == s].mean() for s in systems}
                lst.append(gs["neuron"] - np.mean([gs[s] for s in systems if s != "neuron"]))
                if a is a_theirs:
                    lowest_t += int(min(gs, key=gs.get) == "neuron")
        alt_no, eff_no, gt, gm = map(np.array, (alt_no, eff_no, gain_no_t, gain_no_m))
        out[p] = dict(alt_dev_neuron_minus_other_positive=int((alt_no > 0).sum()), alt_dev_range=[float(alt_no.min()), float(alt_no.max())],
                      effect_neuron_minus_other_mean=float(eff_no.mean()), effect_neuron_minus_other_negative=int((eff_no < 0).sum()),
                      gain_neuron_minus_other_theirs_avg=dict(mean=float(gt.mean()), sd=float(gt.std(ddof=1)), negative=int((gt < 0).sum())),
                      gain_neuron_minus_other_my_avg=dict(mean=float(gm.mean()), sd=float(gm.std(ddof=1)), negative=int((gm < 0).sum())),
                      neuron_lowest_gain_seeds_theirs_avg=lowest_t)
        print(p, json.dumps(out[p]), flush=True)
    print(out["avg_logits_mine"], out["avg_logits_theirs"])
    (R2 / "explain/verify/verify_nonrbp_control_map2b.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
