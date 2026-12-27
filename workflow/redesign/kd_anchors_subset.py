#!/usr/bin/env python3
"""Subset the ENCODE knockdown anchors (round2/kd_anchors) to the experiments whose RBP is in a condition input file
(2026-11-25, user: "加回敲低约束" on the final 368-RBP input rbp368rec). Experiments are renumbered 0..n-1 in their original
order; anchor rows of dropped experiments are removed; every other column is copied unchanged.
Usage: python kd_anchors_subset.py --condition rbp368rec --out kd_anchors_r368
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import R2  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--condition", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    e = np.load(R2 / f"condition/{a.condition}.npz", allow_pickle=True)
    rbps = set(np.asarray(e["rbp_names"])[e["is_rbp"].astype(bool)])
    kx = pd.read_csv(R2 / "kd_anchors/experiments.tsv", sep="\t"); az = np.load(R2 / "kd_anchors/anchors.npz")
    keep = kx.rbp.isin(rbps).to_numpy(); new = np.full(len(kx), -1); new[keep] = np.arange(keep.sum())
    rows = keep[az["exp"]]
    out = R2 / a.out; out.mkdir(exist_ok=True)
    k2 = kx[keep].copy(); k2["exp_original"] = k2["exp"]; k2["exp"] = new[keep]
    k2["rbp_index"] = [list(e["rbp_names"]).index(r) for r in k2.rbp]
    k2.to_csv(out / "experiments.tsv", sep="\t", index=False)
    np.savez(out / "anchors.npz", exp=new[az["exp"][rows]], site=az["site"][rows], dlogit=az["dlogit"][rows],
             weight=az["weight"][rows], significant=az["significant"][rows])
    print(f"kept {keep.sum()} of {len(kx)} experiments ({k2.rbp.nunique()} RBPs), {rows.sum()} of {len(rows)} anchor rows; "
          f"dropped RBPs: {sorted(set(kx.rbp[~keep]))}")


if __name__ == "__main__":
    main()
