#!/usr/bin/env python3
"""How much does the MAP2 cryptic-donor usage gain depend on the random seed of the refitted fold-0 average part
(case_map2_ensemble.py recipe, torch seeds 0-5)? Deviation part ignored (gain at zero centred deviation).
Output: round2/explain/verify/verify_nonrbp_control_avgseed.json"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2, load, logit_u, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
dev = "cuda:0"
sites, ct, R, N, Rc, Nc, F, _, sys_idx, n_sys = load()
train = ~ct.held_out.values.astype(bool)
fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
off = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(off[use].astype(np.float32), device=dev)
g = Genome({"chr2"}); wr = g.windows(["chr2"], [209696349], ["+"])[0].copy(); wa = wr.copy(); wa[209696351 - 209696349 + WIN] = 3
wc = g.windows(["chr2"], [209696350], ["+"])[0].copy()
trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
with torch.no_grad():
    feats = trunk(torch.as_tensor(np.stack([wr, wa, wc]), device=dev)).float()
k = np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == 209696350))[0][0]
out = {"canonical_observed_offset": float(off[k])}
for seed in range(6):
    torch.manual_seed(seed)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    with torch.no_grad():
        a = avg(feats)[:, 0].cpu().numpy().astype(float)
    sg = 1 / (1 + np.exp(-a))
    out[f"seed{seed}"] = dict(cryptic_ref=a[0], cryptic_alt=a[1], canonical_ref=a[2], gain_at_zero_deviation=float(sg[1] - sg[0]))
    print(seed, out[f"seed{seed}"], flush=True)
(R2 / "explain/verify/verify_nonrbp_control_avgseed.json").write_text(json.dumps(out, indent=1))
