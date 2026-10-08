#!/usr/bin/env python3
"""RBP motif profiles around every round-2 site, for the motif-grounded deviation model.

Motifs: the RBP motif catalog built from public databases (ATtRACT 2016, CISBP-RNA 2.00, RBPmap 1.2), restricted to
the RBPs of the condition vector. PWMs whose most likely sequence uses a single letter (homopolymers such as TTTTTTT)
are dropped as uninformative. Each PWM is scanned (log-odds against the catalog background) over the +-400 nt window
in transcript orientation; a position is a hit when the score reaches 85% of the way from the PWM's minimum to its
maximum score. Per RBP (any of its PWMs) the hit density is taken in five regions relative to the site:
[-400,-101], [-100,-21], [-20,+20], [+21,+100], [+101,+400].
Output: round2/embed/motif_profiles.npy [n_sites, n_rbps, 5] float16 and motif_rbps.txt
Usage: python round2_motifs.py --gpu 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CAT = Path("/home2/xyf/project/Fabric_Alphagenome/data/processed/rbp_motif_catalog")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
REGIONS = [(0, 300), (300, 380), (380, 421), (421, 501), (501, 801)]
REL = 0.85


def read_meme(path):
    pwms, cur, name = {}, None, None
    for line in open(path):
        if line.startswith("MOTIF"):
            name = line.split()[1]; cur = []; pwms[name] = cur
        elif cur is not None and line.strip() and line[0] in "0123456789.":
            cur.append([float(x) for x in line.split()])
    return {k: np.array(v) for k, v in pwms.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    bg = json.load(open(CAT / "background.json"))
    bgv = np.array([bg["probabilities"][b] for b in "ACGT"])
    pwms = read_meme(CAT / "rbp_motifs.meme")
    mc = pd.read_csv(CAT / "motif_catalog.tsv", sep="\t")
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"])
    owner = {}
    for _, r in mc.iterrows():
        if len(set(str(r.argmax_ppm_sequence_audit_only))) <= 1:
            continue  # homopolymer consensus
        for g in json.loads(r.factor_gene_names):
            if g in rbp:
                owner.setdefault(g, []).append(r.canonical_pwm_id)
    rbps = [g for g in rbp if g in owner]
    pw_ids = sorted({p for g in rbps for p in owner[g]})
    W = max(len(pwms[p]) for p in pw_ids)
    filt = np.zeros((len(pw_ids), 4, W), np.float32); lo = np.zeros(len(pw_ids)); hi = np.zeros(len(pw_ids))
    for i, p in enumerate(pw_ids):
        m = np.clip(pwms[p], 1e-4, 1); lod = np.log(m / bgv[None])  # [w, 4]
        filt[i, :, :len(m)] = lod.T; lo[i] = lod.min(1).sum(); hi[i] = lod.max(1).sum()
    thr = torch.as_tensor(lo + REL * (hi - lo), dtype=torch.float32, device=dev)
    member = np.zeros((len(rbps), len(pw_ids)), np.float32)
    for k, g in enumerate(rbps):
        for p in owner[g]:
            member[k, pw_ids.index(p)] = 1
    member = torch.as_tensor(member, device=dev)
    Q = np.load(R2 / "embed/site_seq_400.npy")
    onehot = torch.cat([torch.eye(4), torch.zeros(1, 4)]).to(dev)
    filt_t = torch.as_tensor(filt, device=dev)
    out = np.zeros((len(Q), len(rbps), len(REGIONS)), np.float16)
    with torch.no_grad():
        for s in range(0, len(Q), 1024):
            x = onehot[torch.as_tensor(Q[s:s + 1024], device=dev).long()].transpose(1, 2)  # [B,4,801]
            sc = torch.nn.functional.conv1d(x, filt_t)  # [B, P, 801-W+1], window starting at each position
            hit = (sc >= thr[None, :, None]).float()
            hit = torch.nn.functional.pad(hit, (0, W - 1))  # align: hit at start position
            per_rbp = torch.einsum("kp,bpl->bkl", member, hit).clamp(max=1)  # any PWM of the RBP
            out[s:s + 1024] = torch.stack([per_rbp[:, :, a:b].mean(-1) for a, b in REGIONS], -1).cpu().numpy().astype(np.float16)
    np.save(R2 / "embed/motif_profiles.npy", out)
    (R2 / "embed/motif_rbps.txt").write_text("\n".join(rbps) + "\n")
    dens = out.astype(np.float32).mean((0, 2))
    print(f"RBPs with informative PWMs: {len(rbps)}; PWMs {len(pw_ids)}; median hit density {np.median(dens):.4f}")
    for g in ["NOVA1", "NOVA2", "RBFOX1", "PTBP1", "CELF4", "QKI", "MBNL1", "ELAVL4", "RBM5", "SRSF2"]:
        if g in rbps:
            print(f"  {g:7s} PWMs {len(owner[g]):2d} mean hit density {dens[rbps.index(g)]:.4f}")


if __name__ == "__main__":
    main()
