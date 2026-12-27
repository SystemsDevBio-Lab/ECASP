#!/usr/bin/env python3
"""Round 2 with a trainable SpliceAI trunk: the round-1 treatment model's trunk feeds the FiLM deviation part and the
last k trunk segments are fine-tuned end to end with the deviation loss (k = 0 reproduces the frozen-feature model).

Input per site: +-5,300 nt in transcript orientation (10,000 nt of trunk context plus the +-300 nt feature window).
Site features: residual-stream output of each of the four trunk segments at the site, averaged over +-50 nt and over
+-300 nt (4 x 3 x 32 = 384), standardized with fixed statistics of the frozen features, then the same FiLM deviation
part, loss (read-weighted squared error on observed deviations), site sampling and evaluation as round2_train.py.
Trunk batch-normalization statistics stay frozen (site-centred windows differ from the windows they were fitted on).

Usage: python round2_trunk.py --train-segments 1 --fold 0 --gpu 0
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from Bio import SeqIO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import (load, Deviation, centered, logit_u, FOLDS, R2, EPS, MIN_EVAL, MIN_MEAN)  # noqa: E402
from eval_round1 import load_model, BASE  # noqa: E402
from ecasp.train_base.model import Skip, ResidualUnit  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
import os as _os
MODEL = Path(_os.environ["ECASP_TRUNK"]) if "ECASP_TRUNK" in _os.environ else BASE / "models/SpliceAI_round1_treatment_10000_seed1_rs1/seed1/models/model_best.pt"  # ECASP_TRUNK: plan entry 39 correction (lr 4e-4 trunk)
HALF_CTX, FEAT_W = 5000, 300
WIN = HALF_CTX + FEAT_W


class Genome:
    def __init__(self, chroms):
        code = np.full(256, 4, np.uint8)
        for i, c in enumerate("ACGT"):
            code[ord(c)] = i; code[ord(c.lower())] = i
        self.seq = {r.id: code[np.frombuffer(str(r.seq).encode(), np.uint8)]
                    for r in SeqIO.parse("/home1/xyf/data/openspliceai_data/fasta/genome.fa", "fasta") if r.id in chroms}
        self.comp = np.array([3, 2, 1, 0, 4], np.uint8)

    def windows(self, chrom, pos, strand):
        out = np.full((len(pos), 2 * WIN + 1), 4, np.uint8)
        for k, (c, p, s) in enumerate(zip(chrom, pos, strand)):
            g = self.seq[c]; a, b = p - 1 - WIN, p + WIN
            w = g[max(a, 0):min(b, len(g))]
            out[k, max(0, -a):max(0, -a) + len(w)] = w
            if s == "-":
                out[k] = self.comp[out[k][::-1]]
        return out


class TrunkFeatures(nn.Module):
    def __init__(self, k_train, mu, sd, model_path=None):
        super().__init__()
        self.m = load_model(MODEL if model_path is None else model_path, "cpu")
        units = list(self.m.residual_units)
        self.segments = [units[5 * i:5 * i + 5] for i in range(4)]
        self.k_train = k_train
        for p in self.m.parameters():
            p.requires_grad = False
        for seg in self.segments[4 - k_train:]:
            for mod in seg:
                for p in mod.parameters():
                    p.requires_grad = True
        self.register_buffer("onehot", torch.cat([torch.eye(4), torch.zeros(1, 4)]))
        self.register_buffer("mu", torch.as_tensor(mu)); self.register_buffer("sd", torch.as_tensor(sd))

    def train(self, mode=True):
        super().train(mode)
        for mod in self.m.modules():  # keep batch-normalization statistics frozen
            if isinstance(mod, nn.BatchNorm1d):
                mod.eval()
        return self

    def forward(self, codes):
        x = self.onehot[codes.long()].transpose(1, 2)
        feats = []
        with torch.set_grad_enabled(False):
            out = self.m.initial_conv(x); out, skip = self.m.initial_skip(out, 0)
        for i, seg in enumerate(self.segments):
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= 4 - self.k_train):
                for mod in seg:
                    if isinstance(mod, ResidualUnit):
                        out, skip = mod(out, skip)
                    else:
                        feats.append(out[:, :, HALF_CTX:-HALF_CTX])  # [B, 32, 601]
                        out, skip = mod(out, skip)
        c = FEAT_W
        blocks = []
        for h in (0, 50, 300):
            blocks.append(torch.stack([f[:, :, c - h:c + h + 1].mean(-1) for f in feats], 1))  # [B, 4, 32]
        z = torch.stack(blocks, 2).reshape(codes.shape[0], -1)  # [B, 4, 3, 32] -> 384, same order as site_features.npy
        return (z - self.mu) / self.sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-segments", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--trunk-lr", type=float, default=3e-5)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load()
    held_ct = ct.held_out.values.astype(bool); train_ct = ~held_ct
    chrom, split = sites.chrom.values, sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None, :]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); usable = covm.sum(1) >= 2
    u = np.where((N >= MIN_EVAL) & train_ct[None, :], R / np.maximum(N, 1), np.nan)
    hd_genes = set(sites.gene.values[np.nan_to_num(np.nanmax(u, 1) - np.nanmin(u, 1)) >= 0.2])
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    fit_idx = np.nonzero(fit & usable & alt)[0]; val_idx = np.nonzero(val & usable)[0]; ev_idx = np.nonzero(ev)[0]
    obs_dev = L - offset[:, None]
    hd = np.isin(sites.gene.values[fit_idx], list(hd_genes)); pool_hd = fit_idx[hd]
    hd_all = np.isin(sites.gene.values, list(hd_genes))
    genome = Genome(set(chrom))
    print(f"trunk segments trained {args.train_segments}, fold {args.fold}: fit {len(fit_idx)}, val {len(val_idx)}, eval {len(ev_idx)}", flush=True)

    trunk = TrunkFeatures(args.train_segments, mu.astype(np.float32), sd.astype(np.float32)).to(dev)
    head = Deviation("film", 384, X_cond_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
    params = [{"params": head.parameters(), "lr": args.lr}]
    tp = [p for p in trunk.parameters() if p.requires_grad]
    if tp:
        params.append({"params": tp, "lr": args.trunk_lr})
    opt = torch.optim.AdamW(params, weight_decay=args.wd)
    X_cond = torch.as_tensor(X_cond_np, device=dev)
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    trm = T(train_ct)

    def predict(idx):
        trunk.eval(); head.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 256):
                b = idx[s:s + 256]
                codes = T(genome.windows(chrom[b], sites.pos.values[b], sites.strand.values[b]))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f = trunk(codes)
                out.append(head(f.float(), X_cond).cpu().numpy())
        return np.concatenate(out)

    def corr_metric(D, idx, rows=None):
        Lo = L[idx]; No = N[idx]; cov = No >= MIN_EVAL; covt = cov & train_ct[None]; ok = covt.sum(1) >= 2
        if rows is not None:
            ok = ok & rows[idx]
        om = np.nanmean(np.where(covt, Lo, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
        res = {}
        for name, cols in (("training_cell_types", train_ct), ("held_out_cell_types", held_ct)):
            sel = cov & cols[None] & ok[:, None]
            res[name] = {"corr": float(np.corrcoef((Lo - om)[sel], (D - pm)[sel])[0, 1]), "pairs": int(sel.sum())}
        return res

    best, bad, best_state, best_ep = -np.inf, 0, None, 0
    steps = len(fit_idx) // args.batch
    t0 = time.time()
    for ep in range(args.epochs):
        trunk.train(); head.train()
        for it in range(steps):
            idx = np.concatenate([rng.choice(pool_hd, args.batch // 2), rng.choice(fit_idx, args.batch // 2)])
            codes = T(genome.windows(chrom[idx], sites.pos.values[idx], sites.strand.values[idx]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = trunk(codes)
            d = centered(head(f.float(), X_cond), T(covm[idx]))
            nn_ = T(Nc[idx]); cov = (nn_ > 0) & trm[None] & T(covm[idx])
            t = T(np.nan_to_num(obs_dev[idx]).astype(np.float32)); w = cov.float() * nn_ / (nn_ + 50.0)
            loss = ((d - t) ** 2 * w).sum() / w.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
        vc = corr_metric(predict(val_idx), val_idx)["training_cell_types"]["corr"]
        print(f"  epoch {ep + 1}: validation deviation correlation {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc > best + 1e-4:
            best, bad, best_ep = vc, 0, ep + 1
            best_state = ({k: v.detach().clone() for k, v in trunk.state_dict().items()}, {k: v.detach().clone() for k, v in head.state_dict().items()})
        else:
            bad += 1
            if bad >= args.patience:
                break
    trunk.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    D = predict(ev_idx)
    res = corr_metric(D, ev_idx)
    for k, v in corr_metric(D, ev_idx, hd_all).items():
        res["high_dtu_genes_" + k] = v
    name = f"film_trunk{args.train_segments}_fold{args.fold}_seed{args.seed}{args.tag}"
    out = dict(design="film", inputs=f"trunk{args.train_segments}", fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best, **res)
    od = R2 / "runs"
    (od / f"{name}.json").write_text(json.dumps(out, indent=1))
    np.save(od / f"{name}_pred.npy", D.astype(np.float16)); np.save(od / f"{name}_idx.npy", ev_idx)
    torch.save({"trunk": best_state[0], "head": best_state[1]}, od / f"{name}.pt")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
