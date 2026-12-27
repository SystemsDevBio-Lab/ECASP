#!/usr/bin/env python3
"""Rebuild the anchored-span projection of sys_train.py --cond-span anchored from a SAVED checkpoint, without retraining
(plan supplement 2026-10-16, after entry 86).

The projection P is the identity on every input the training loss sees (training systems' standardized vectors and
the knockdown-perturbed vectors), so a run trained with --cond-span anchored has bit-identical weights to the run
without it (checked on 15 plain-fold pairs). Training with the projection therefore equals training without it and
then feeding P x to the condition network at inference. This module computes that P for an existing kdsyslnonly-style
checkpoint from what the checkpoint stores (fold, held-out system or group, train_units, mu_c, sd_c) plus the anchor
tables, exactly as sys_train.py does: centred training-system vectors (float64) stacked with the unit vectors of the
RBPs of the usable anchor experiments (matched units all in training, >= 20 significant anchors on the run's training
chromosomes, not excluded), SVD, P = V V'.
As a script it verifies the rebuilt P against the P saved by the retrained kdsyslnspan runs (plain folds and, where
present, held-out systems), and checks that the kdsyslnonly checkpoint with P applied reproduces the kdsyslnspan
run's saved held-out predictions.
Usage: python sys_span_posthoc.py [--seeds 1 2 3] [--loso]; library: anchored_span_proj(checkpoint_dict) -> P [G, G] float32
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2  # noqa: E402
from sys_train import SYS, BOSS6, condition_file  # noqa: E402
from sys_compare import find  # noqa: E402

MATCH = {"HepG2": "endoderm", "K562": "blood", "hNSC": "neural progenitor"}


def anchored_span_proj(d):
    """d = torch.load(<run>.pt). Returns (P float32 [G, G], info dict)."""
    c = d["config"]; assert c["unit"] == "system" and c["anchors"] > 0 and c["cond_pcs"] == 0
    e = np.load(condition_file(c), allow_pickle=True); lc = e["log_cpm"][145:160].astype(np.float32)  # 2026-11-25: the run's own input (was paper755 only)
    trs = np.asarray(d["train_units"]).astype(bool); Z = ((lc - d["mu_c"]) / d["sd_c"]).astype(np.float32)
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); chrom, split = sites.chrom.values, sites.split.values
    fit = (split == "train") & ~np.isin(chrom, FOLDS[c["fold"]]) if c["fold"] >= 0 else split == "train"
    ad = c.get("anchor_dir", "kd_anchors")  # older checkpoints have no anchor_dir: the full anchor set
    az = np.load(R2 / ad / "anchors.npz"); kx = pd.read_csv(R2 / ad / "experiments.tsv", sep="\t")
    gname = {g: i for i, g in enumerate(e["rbp_names"])}; exp_r = np.array([gname[r] for r in kx.rbp])
    exp_units = [np.array([SYS.index(MATCH[cell])]) for cell in kx.cell]
    keep_exp = np.array([bool(trs[u].all()) for u in exp_units])
    if c.get("anchor_exclude_frac", 0) > 0:
        cand = np.flatnonzero(kx.source.str.startswith("ENCODE").values); ex_rng = np.random.default_rng(c["anchor_exclude_seed"])
        keep_exp[sorted(ex_rng.choice(cand, int(round(c["anchor_exclude_frac"] * len(cand))), replace=False).tolist())] = False
    a_exp, a_site, a_sig = az["exp"], az["site"], az["significant"]
    a_fit = np.nonzero(fit[a_site] & keep_exp[a_exp])[0]; a_fit_sig = a_fit[a_sig[a_fit]]
    n_sig = np.bincount(a_exp[a_fit_sig], minlength=len(kx)); exp_ok = (n_sig >= 20) & keep_exp
    span_genes = np.unique(exp_r[exp_ok]); G = Z.shape[1]
    Ztr = Z[trs].astype(np.float64); Ztr -= Ztr.mean(0)
    B = np.concatenate([Ztr, np.eye(G)[span_genes]], 0)
    sv, Vt = np.linalg.svd(B, full_matrices=False)[1:]; rank = int((sv > sv[0] * 1e-6).sum()); V = Vt[:rank].T
    P = (V @ V.T).astype(np.float32)
    return P, dict(rank=rank, n_training_units=int(trs.sum()), n_anchored_genes=int(len(span_genes)), usable_experiments=int(exp_ok.sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3]); ap.add_argument("--loso", action="store_true")
    args = ap.parse_args()
    hos = [""] + (SYS if args.loso else [])
    worst_P, worst_pred, n = 0.0, 0.0, 0
    for ho in hos:
        for f in range(5):
            for s in args.seeds:
                pn, pb = find("kdsyslnspan", f, s, ho), find("kdsyslnonly", f, s, ho)
                if pn is None or pb is None:
                    continue
                dn = torch.load(f"{pn}.pt", map_location="cpu", weights_only=False); db = torch.load(f"{pb}.pt", map_location="cpu", weights_only=False)
                P, info = anchored_span_proj(db)
                dP = float(np.abs(P - dn["proj"]).max()); dW = max((dn["state"][k] - db["state"][k]).abs().max().item() for k in dn["state"])
                assert dW == 0.0, (pn, dW)
                # predictions: kdsyslnspan saved pred.npy versus the kdsyslnonly model fed P x (held-out rows only differ)
                from sys_train import Model, load_inputs  # noqa: E402
                c = db["config"]; e = np.load(R2 / "condition/paper755.npz", allow_pickle=True); lc = e["log_cpm"][145:160].astype(np.float32)
                X = ((lc - db["mu_c"]) / db["sd_c"]).astype(np.float32); trs = np.asarray(db["train_units"]).astype(bool)
                Xp = np.where(trs[:, None], X, (X @ P).astype(np.float32)).astype(np.float32)
                m = Model("film", len(db["mu"]), lc.shape[1], c["rank"], c["hidden"], c["dropout"], c["cond"]); m.load_state_dict(db["state"]); m.eval()
                idx = np.load(f"{pn}_idx.npy"); pred = np.load(f"{pn}_pred.npy").astype(np.float32)
                if "F_all" not in globals():
                    globals()["F_all"] = load_inputs(c["inputs"])
                F = F_all[idx]; Fs = ((F - db["mu"]) / db["sd"]).astype(np.float32)
                with torch.no_grad():
                    out = np.concatenate([m(torch.as_tensor(Fs[i:i + 8192]), torch.as_tensor(Xp)).numpy() for i in range(0, len(Fs), 8192)])
                dpred = float(np.abs(out.astype(np.float16).astype(np.float32) - pred).max()) / max(float(np.abs(pred).max()), 1e-6)
                worst_P, worst_pred, n = max(worst_P, dP), max(worst_pred, dpred), n + 1
                print(f"{Path(pn).name}: rank {info['rank']} (saved {dn['config'].get('cond_span')}, json rank check {info}); max |P_rebuilt - P_saved| {dP:.1e}; weights identical; "
                      f"max rel diff of held-out predictions (float16 storage) {dpred:.1e}", flush=True)
    print(f"{n} runs: worst projection difference {worst_P:.1e}, worst relative prediction difference {worst_pred:.1e}")


if __name__ == "__main__":
    main()
