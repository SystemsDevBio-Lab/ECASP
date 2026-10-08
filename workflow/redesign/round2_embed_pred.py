#!/usr/bin/env python3
"""Sequence-only gene context: splice sites predicted by the frozen round-1 treatment model (acceptor or donor
probability >= 0.3 in its tracks), with the same 384 trunk features as the labelled sites (four segments x {site,
+-50, +-300} x 32) plus type, relative position along the gene and predicted probability.
Output: round2/embed/pred_sites.npz (gene index per split, split, offset, type, prob, relpos) and pred_features.npy.
Usage: python round2_embed_pred.py --gpu 0
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecasp.train_base.model import Skip  # noqa: E402
from eval_round1 import load_model, gene_rows, SL  # noqa: E402

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
MODEL = BASE / "models/SpliceAI_round1_treatment_10000_seed1_rs1/seed1/models/model_best.pt"
THR = 0.3


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.cuda.set_device(dev)
    model = load_model(MODEL, dev); feats = []
    for m in model.residual_units:
        if isinstance(m, Skip):
            m.register_forward_hook(lambda mod, inp, out: feats.append(inp[0]))
    crop = int(model.CL // 2)
    recs = {k: [] for k in ("split", "gene", "gene_name", "offset", "type", "prob", "relpos")}; F_all = []
    for split in ("train", "validation", "test"):
        t = np.load(BASE / f"round2/embed/tracks_{split}.npz"); offs = t["offsets"]; acc, don = t["acceptor"], t["donor"]
        rows = gene_rows(BASE / f"datasets/treatment/datafile_{split}.h5")
        assert [r["name"] for r in rows] == list(t["genes"])
        win_gene = np.concatenate([[g] * r["n_windows"] for g, r in enumerate(rows)]); win_j = np.concatenate([np.arange(r["n_windows"]) for r in rows])
        w = 0
        with h5py.File(BASE / f"datasets/treatment/dataset_{split}.h5", "r") as f:
            for i in range(len(f.keys()) // 2):
                X = f[f"X{i}"][:]
                for s0 in range(0, len(X), 24):
                    x = torch.tensor(X[s0:s0 + 24].transpose(0, 2, 1), dtype=torch.float32, device=dev)
                    feats.clear()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        model(x)
                    Fm = torch.stack([q.float()[:, :, crop:-crop] for q in feats], 1)  # [B,4,32,SL]
                    cs = torch.nn.functional.pad(Fm.cumsum(-1), (1, 0))
                    for k in range(x.shape[0]):
                        g, j = int(win_gene[w + s0 + k]), int(win_j[w + s0 + k])
                        L = len(rows[g]["lab"]); lo, hi = j * SL, min((j + 1) * SL, L)
                        a_ = acc[offs[g] + lo:offs[g] + hi].astype(np.float32); d_ = don[offs[g] + lo:offs[g] + hi].astype(np.float32)
                        for typ, tr in (("acceptor", a_), ("donor", d_)):
                            loc = np.nonzero(tr >= THR)[0]
                            if len(loc) == 0:
                                continue
                            lt = torch.as_tensor(loc, device=dev); blocks = []
                            for h in (0, 50, 300):
                                l0 = (lt - h).clamp(0, hi - lo); l1 = (lt + h + 1).clamp(0, hi - lo)
                                blocks.append((cs[k][:, :, l1] - cs[k][:, :, l0]) / (l1 - l0).float())
                            F_all.append(torch.stack(blocks, 0).permute(3, 1, 0, 2).reshape(len(loc), -1).cpu().numpy().astype(np.float16))
                            recs["split"] += [split] * len(loc); recs["gene"] += [g] * len(loc); recs["gene_name"] += [rows[g]["name"]] * len(loc)
                            recs["offset"] += list(lo + loc); recs["type"] += [typ] * len(loc); recs["prob"] += list(tr[loc]); recs["relpos"] += list((lo + loc) / L)
                    w += 0
                w += len(X)
                if i % 20 == 0:
                    print(split, "shard", i, "predicted sites so far", sum(len(a) for a in F_all), flush=True)
    np.save(BASE / "round2/embed/pred_features.npy", np.concatenate(F_all))
    np.savez(BASE / "round2/embed/pred_sites.npz", **{k: np.asarray(v) for k, v in recs.items()})
    print("predicted sites", len(recs["gene"]))


if __name__ == "__main__":
    main()
