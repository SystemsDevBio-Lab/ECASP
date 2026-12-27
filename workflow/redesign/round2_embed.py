#!/usr/bin/env python3
"""Round 2 site inputs (ECASP_IMPROVEMENT_PLAN_zh.md, items 13-14), from the frozen round-1 treatment model.

For every site in round2/usage/sites.tsv: the 32-channel residual-stream features at the end of each of the four
trunk segments (after residual units 4, 8, 12, 16), taken at the site, averaged over +-50 nt and averaged over
+-300 nt (within the 5,000-nt output window), i.e. 4 x 3 x 32 = 384 numbers, all computed from sequence only.
Also saved: the model's probability for the site's own class at the site, and, per gene, the acceptor and donor
probability tracks (float16), from which the optional predicted-structure inputs are derived later.

Output (round2/embed/): site_features.npy [n_sites, 4, 3, 32] float16, site_prob.npy [n_sites] float32,
tracks_<split>.npz (gene names, offsets, acceptor, donor).
Usage: python round2_embed.py --gpu 0 [--model other_round1_model.pt --out other_dir]  (the defaults are the frozen inputs)
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecasp.train_base.model import Skip  # noqa: E402
from eval_round1 import load_model, gene_rows, SL  # noqa: E402

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
MODEL = BASE / "models/SpliceAI_round1_treatment_10000_seed1_rs1/seed1/models/model_best.pt"
OUT = BASE / "round2/embed"
HALF = (0, 50, 300)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--model", default=str(MODEL)); ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.cuda.set_device(dev)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(Path(args.model), dev)
    feats = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: feats.append(inp[0]))
             for m in model.residual_units if isinstance(m, Skip)]
    assert len(hooks) == 4
    crop = int(model.CL // 2)

    sites = pd.read_csv(BASE / "round2/usage/sites.tsv", sep="\t")
    cls_of = np.where(sites.type.values == "donor", 2, 1)
    site_feat = np.zeros((len(sites), 4, 3, 32), np.float16)
    site_prob = np.full(len(sites), np.nan, np.float32)
    done = np.zeros(len(sites), bool)
    for split in ("train", "validation", "test"):
        rows = gene_rows(BASE / f"datasets/treatment/datafile_{split}.h5")
        gidx = {r["name"]: i for i, r in enumerate(rows)}
        # sites of this split -> (gene index, offset along the strand-oriented gene sequence)
        sub = sites.index[sites.split == split].values
        off = np.empty(len(sub), np.int64); gi = np.empty(len(sub), np.int64)
        for k, s in enumerate(sub):
            r = rows[gidx[sites.gene.values[s]]]
            p = int(sites.pos.values[s])
            off[k] = p - r["start"] if r["strand"] == "+" else r["end"] - p
            gi[k] = gidx[sites.gene.values[s]]
        win_gene = np.concatenate([[g] * r["n_windows"] for g, r in enumerate(rows)])
        win_j = np.concatenate([np.arange(r["n_windows"]) for r in rows])
        gw = gi * 10 ** 6 + off // SL  # (gene, window) key per site
        order = np.argsort(gw); gw_sorted = gw[order]
        tracks_a, tracks_d = [np.zeros(len(r["lab"]), np.float16) for r in rows], [np.zeros(len(r["lab"]), np.float16) for r in rows]
        w = 0
        with h5py.File(BASE / f"datasets/treatment/dataset_{split}.h5", "r") as f:
            n = len(f.keys()) // 2
            for i in range(n):
                X = f[f"X{i}"][:]
                for s0 in range(0, len(X), args.batch):
                    x = torch.tensor(X[s0:s0 + args.batch].transpose(0, 2, 1), dtype=torch.float32, device=dev)
                    feats.clear()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x)
                    p = torch.softmax(logits.float(), 1)  # [B,3,SL]
                    F = torch.stack([t.float()[:, :, crop:-crop] for t in feats], 1)  # [B,4,32,SL]
                    cs = torch.nn.functional.pad(F.cumsum(-1), (1, 0))  # [B,4,32,SL+1]
                    for k in range(x.shape[0]):
                        g, j = int(win_gene[w + s0 + k]), int(win_j[w + s0 + k])
                        lo, hi = j * SL, min((j + 1) * SL, len(rows[g]["lab"]))
                        tracks_a[g][lo:hi] = p[k, 1, :hi - lo].cpu().numpy().astype(np.float16)
                        tracks_d[g][lo:hi] = p[k, 2, :hi - lo].cpu().numpy().astype(np.float16)
                        key = g * 10 ** 6 + j
                        a_, b_ = np.searchsorted(gw_sorted, key), np.searchsorted(gw_sorted, key, side="right")
                        if a_ == b_:
                            continue
                        idx = order[a_:b_]; local = torch.tensor(off[idx] - lo, device=dev)
                        blocks = []
                        for h in HALF:
                            l0 = (local - h).clamp(0, hi - lo); l1 = (local + h + 1).clamp(0, hi - lo)
                            seg = (cs[k][:, :, l1] - cs[k][:, :, l0]) / (l1 - l0).float()  # [4,32,n]
                            blocks.append(seg)
                        site_feat[sub[idx]] = torch.stack(blocks, 0).permute(3, 1, 0, 2).cpu().numpy().astype(np.float16)
                        c = torch.tensor(cls_of[sub[idx]], device=dev)
                        site_prob[sub[idx]] = p[k, c, local].cpu().numpy()
                        done[sub[idx]] = True
                w += len(X)
                print(f"{split}: shard {i + 1}/{n}", flush=True)
        lens = np.array([len(t) for t in tracks_a]); offs = np.concatenate([[0], np.cumsum(lens)])
        np.savez(out / f"tracks_{split}.npz", genes=np.array([r["name"] for r in rows]), offsets=offs,
                 acceptor=np.concatenate(tracks_a), donor=np.concatenate(tracks_d),
                 chrom=np.array([r["chrom"] for r in rows]), strand=np.array([r["strand"] for r in rows]),
                 start=np.array([r["start"] for r in rows]), end=np.array([r["end"] for r in rows]))
    assert done.all(), f"{(~done).sum()} sites not reached"
    np.save(out / "site_features.npy", site_feat); np.save(out / "site_prob.npy", site_prob)
    print("sites", len(sites), "| median own-class probability", float(np.nanmedian(site_prob)))


if __name__ == "__main__":
    main()
