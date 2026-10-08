#!/usr/bin/env python3
"""Case study: DDD variant chr2:209,696,351 G>T in MAP2 (Fig. 5h-i of the manuscript) with the redesigned model.

Models never trained on chr2: the round-2 FiLM deviation parts of CV fold 0 (seeds 1-3, run tag v2), and an average
part fitted here on the same fold-0 training sites (MLP from site features to the observed mean logit usage).
Steps
 1. Round-1 base model on reference and alternative sequence (+-5,300 nt windows): donor probability at the canonical
    donor (209,696,350) and the strongest donor gained within +-200 nt (cryptic donor).
 2. Site features (four trunk segments at the site, +-50, +-300) for the canonical donor on the reference sequence and
    the cryptic donor on the alternative sequence; predicted usage per cell type = sigmoid(average + deviation).
 3. RBP attribution for the cryptic donor's deviation in each neuron cell type: gradient x input over the condition
    vector (system part plus cell-type-minus-system part), summed per RBP; rank of NOVA1 among 356 RBPs, per seed.
Usage: python case_map2.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

CHROM, VPOS, REF, ALT, DONOR = "chr2", 209696351, "G", "T", 209696350


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.manual_seed(0)
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    train_ct = ~ct.held_out.values
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    # average part on fold-0 training sites
    Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()

    # reference / alternative windows centred on the variant
    g = Genome({CHROM})
    ref = g.windows([CHROM], [VPOS], ["+"])[0]
    assert "ACGTN"[ref[WIN]] == REF, f"reference base at the variant is {'ACGTN'[ref[WIN]]}"
    alt = ref.copy(); alt[WIN] = "ACGT".index(ALT)
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    # base-model donor probabilities over the central 601 nt (positions VPOS-300 .. VPOS+300)
    with torch.no_grad():
        p = []
        for w in (ref, alt):
            x = trunk.onehot[torch.as_tensor(w[None], device=dev).long()].transpose(1, 2)
            p.append(torch.softmax(trunk.m(x).float(), 1)[0].cpu().numpy())  # [3, 601]
    pos = np.arange(VPOS - 300, VPOS + 301)
    don_ref, don_alt = p[0][2], p[1][2]
    i_can = int(np.nonzero(pos == DONOR)[0][0])
    gain = don_alt - don_ref; near = np.abs(pos - VPOS) <= 200; near[i_can] = False
    i_cry = int(np.argmax(np.where(near, gain, -1)))
    res = {"canonical_donor": {"pos": DONOR, "p_ref": float(don_ref[i_can]), "p_alt": float(don_alt[i_can]), "donor_loss": float(don_ref[i_can] - don_alt[i_can])},
           "cryptic_donor": {"pos": int(pos[i_cry]), "p_ref": float(don_ref[i_cry]), "p_alt": float(don_alt[i_cry]), "donor_gain": float(gain[i_cry])}}
    print(json.dumps(res, indent=1))

    def site_windows(seq_center, site_pos):
        """window centred on site_pos, built from the variant-centred window (shift is within the +-5,300 margin)"""
        full = g.windows([CHROM], [site_pos], ["+"])[0]
        if seq_center is alt:
            k = VPOS - site_pos + WIN; full = full.copy(); full[k] = "ACGT".index(ALT)
        return full
    w_can_ref = site_windows(ref, DONOR); w_cry_alt = site_windows(alt, int(pos[i_cry])); w_cry_ref = site_windows(ref, int(pos[i_cry]))
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([w_can_ref, w_cry_ref, w_cry_alt]), device=dev))
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    X_cond = torch.tensor(X_cond_np, device=dev, requires_grad=True)
    neuron = np.nonzero(ct.system.values == "neuron")[0]
    usage, ranks, top = {}, {}, {}
    for seed in (1, 2, 3):
        head = Deviation("film", 384, X_cond_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
        head.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); head.eval()
        D = head(feats.float(), X_cond)  # [3 sites, 145 cell types]
        Dc = D - D[:, torch.as_tensor(train_ct, device=dev)].mean(1, keepdim=True)
        a = avg(feats.float())[:, 0:1]
        usage[seed] = torch.sigmoid(a + Dc).detach().cpu().numpy()
        # attribution for the cryptic donor (alt) in neuron cell types
        X_cond.grad = None
        Dc[2, torch.as_tensor(neuron, device=dev)].sum().backward()
        gx = (X_cond.grad * X_cond).detach().cpu().numpy()[neuron]  # [neuron types, 2*nr]
        contrib = (gx[:, :nr] + gx[:, nr:]).mean(0)
        order = np.argsort(-contrib)
        ranks[seed] = {r: int(np.nonzero(order == rbp.index(r))[0][0]) + 1 for r in ["NOVA1", "NOVA2", "SRRM4", "ELAVL4", "RBM5", "SRSF2", "PTBP2", "CELF4"]}
        top[seed] = [rbp[i] for i in order[:10]]
    U = np.mean([usage[s] for s in usage], 0)  # [3, 145]
    sysn = ct.system.values
    by_sys = {s: {"canonical_ref": float(U[0][sysn == s].mean()), "cryptic_ref": float(U[1][sysn == s].mean()),
                  "cryptic_alt": float(U[2][sysn == s].mean())} for s in sorted(set(sysn))}
    for s in by_sys:
        by_sys[s]["cryptic_gain"] = by_sys[s]["cryptic_alt"] - by_sys[s]["cryptic_ref"]
    res.update(predicted_usage_by_system=by_sys, nova1_rank_by_seed={s: ranks[s]["NOVA1"] for s in ranks},
               rbp_ranks_by_seed=ranks, top10_by_seed=top)
    (R2 / "case_map2.json").write_text(json.dumps(res, indent=1))
    print("predicted cryptic-donor gain by system (alt minus ref usage):")
    for s, v in sorted(by_sys.items(), key=lambda kv: -kv[1]["cryptic_gain"]):
        print(f"   {s:20s} {v['cryptic_gain']:+.4f}  (canonical donor usage in reference {v['canonical_ref']:.3f})")
    print("ranks among", nr, "RBPs:", json.dumps(ranks)); print("top 10:", json.dumps(top))


if __name__ == "__main__":
    main()
