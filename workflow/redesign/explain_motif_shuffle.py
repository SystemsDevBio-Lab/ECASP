#!/usr/bin/env python3
"""Composition-matched control motifs for the motif-grounding tests: every catalog PWM with its columns (positions)
shuffled, scanned exactly like round2_motifs.py (same RBP -> PWM assignment, homopolymer PWMs dropped, hit when the
log-odds score reaches 85% of the PWM's range, any PWM of the RBP, density per region). A shuffled PWM keeps the
letter composition and information content of the real one but not its order, so an association that survives for
the real motif and not for its shuffles is tied to the motif rather than to base composition.

Sites: the data-level and fold-0 model-level site sets of explain_motif_common.site_sets.
Output: R2/explain/motif/shuffled_profiles.npz (idx, dens [n_sites, n_shuffles, 127, 5] float16); also checks that the
unshuffled scan reproduces round2/embed/motif_profiles.npy on these sites.
Usage: python explain_motif_shuffle.py --gpu 0 --shuffles 10
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_motifs import read_meme, CAT, REGIONS, REL  # noqa: E402
from explain_motif_common import OUT, R2, base_data, site_sets  # noqa: E402


def scan(Q, filts, thr, member, W, dev, bs=512):
    onehot = torch.cat([torch.eye(4), torch.zeros(1, 4)]).to(dev)
    out = np.zeros((len(Q), member.shape[0], len(REGIONS)), np.float16)
    with torch.no_grad():
        for s in range(0, len(Q), bs):
            x = onehot[torch.as_tensor(Q[s:s + bs], device=dev).long()].transpose(1, 2)
            sc = torch.nn.functional.conv1d(x, filts)
            hit = torch.nn.functional.pad((sc >= thr[None, :, None]).float(), (0, W - 1))
            per = torch.einsum("kp,bpl->bkl", member, hit).clamp(max=1)
            out[s:s + bs] = torch.stack([per[:, :, a:c].mean(-1) for a, c in REGIONS], -1).cpu().numpy().astype(np.float16)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--shuffles", type=int, default=10)
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    b = base_data(); sets = site_sets(b)
    idx = np.union1d(sets["data"], sets["fold0_alt"])
    bg = json.load(open(CAT / "background.json")); bgv = np.array([bg["probabilities"][x] for x in "ACGT"])
    pwms = read_meme(CAT / "rbp_motifs.meme"); mc = pd.read_csv(CAT / "motif_catalog.tsv", sep="\t")
    rbp = b["names"]; owner = {}
    for _, r in mc.iterrows():
        if len(set(str(r.argmax_ppm_sequence_audit_only))) <= 1:
            continue
        for g in json.loads(r.factor_gene_names):
            if g in rbp:
                owner.setdefault(g, []).append(r.canonical_pwm_id)
    rbps = [g for g in rbp if g in owner]
    assert rbps == b["mrbps"], "RBP order differs from motif_rbps.txt"
    pw_ids = sorted({p for g in rbps for p in owner[g]})
    W = max(len(pwms[p]) for p in pw_ids)
    member = np.zeros((len(rbps), len(pw_ids)), np.float32)
    for k, g in enumerate(rbps):
        for p in owner[g]:
            member[k, pw_ids.index(p)] = 1
    member = torch.as_tensor(member, device=dev)
    Q = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx])

    def build(shuffle_seed):
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        filt = np.zeros((len(pw_ids), 4, W), np.float32); lo = np.zeros(len(pw_ids)); hi = np.zeros(len(pw_ids)); same = 0
        for i, p in enumerate(pw_ids):
            m = np.clip(pwms[p], 1e-4, 1)
            if rng is not None:
                cons = m.argmax(1); best = None
                for _ in range(50):  # prefer a rearrangement whose consensus differs from the real one
                    perm = rng.permutation(len(m))
                    if best is None:
                        best = perm
                    if not np.array_equal(cons[perm], cons):
                        best = perm; break
                else:
                    same += 1
                m = m[best]
            lod = np.log(m / bgv[None])
            filt[i, :, :len(m)] = lod.T; lo[i] = lod.min(1).sum(); hi[i] = lod.max(1).sum()
        thr = torch.as_tensor(lo + REL * (hi - lo), dtype=torch.float32, device=dev)
        return torch.as_tensor(filt, device=dev), thr, same

    f0, t0, _ = build(None)
    real = scan(Q, f0, t0, member, W, dev)
    ref = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[idx])
    err = float(np.abs(real.astype(np.float32) - ref.astype(np.float32)).max())
    print(f"sites {len(idx)}; PWMs {len(pw_ids)}; unshuffled scan vs motif_profiles.npy max abs difference {err:.2e}", flush=True)
    out = np.zeros((len(idx), args.shuffles, len(rbps), len(REGIONS)), np.float16)
    for s in range(args.shuffles):
        f, t, same = build(1000 + s)
        out[:, s] = scan(Q, f, t, member, W, dev)
        print(f"  shuffle {s}: PWMs whose consensus could not be changed {same}; mean density {out[:, s].astype(np.float32).mean():.4f} "
              f"(real {real.astype(np.float32).mean():.4f})", flush=True)
    np.savez(OUT / "shuffled_profiles.npz", idx=idx, dens=out, check_max_abs_diff=err)


if __name__ == "__main__":
    main()
