#!/usr/bin/env python3
"""Positional RNA-map contrast with composition-matched controls.

For each literature motif and RBP: contrast = mean Welch t (high vs low motif density) over the downstream intron of
donors (+21..+100, +101..+400) minus the mean over the upstream intron of acceptors (-400..-101, -100..-21). The RNA
map (downstream binding -> inclusion, upstream binding -> skipping) predicts a positive contrast. The same contrast is
computed for every composition-matched rearranged k-mer (explain_motif_common.composition_controls); z and the share
of controls with a contrast at least as large tell whether the positional pattern belongs to the motif or to its
letter composition. Per-site values: data (observed deviation correlation with expression, raw and with 10 principal
components of the other RBPs removed; explain_motif_data.py) and model (normalized ensemble gradient and the two
half-ensembles; explain_motif_model.py).
Output: R2/explain/motif/contrast.tsv
Usage: python explain_motif_contrast.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_motif_common import OUT, R2, CANONICAL, base_data, kmer_density, composition_controls, motif_groups, shift_stats  # noqa: E402

DOWN = [("donor", 3), ("donor", 4)]; UP = [("acceptor", 0), ("acceptor", 1)]


def contrasts(V, seq, types, pats):
    """[n_patterns, Q] contrast for each pattern and column of V."""
    dens = np.stack([kmer_density(seq, p) for p in pats], 1)  # [n, P, 5]
    g = motif_groups(dens, types)
    t = {key: shift_stats(V, *g[key])[1] for key in DOWN + UP}
    return np.nanmean([t[k] for k in DOWN], 0) - np.nanmean([t[k] for k in UP], 0)


def main():
    b = base_data(); sites = b["sites"]; names = b["names"]
    dz = np.load(OUT / "data_level.npz", allow_pickle=True); mz = np.load(OUT / "model_level.npz", allow_pickle=True)
    sources = {"data_raw": (dz["idx"], dz["C_raw"]), "data_residual_10pc": (dz["idx"], dz["C_res10"]),
               "model_gradient_ensemble": (mz["idx"], mz["ens"]), "model_gradient_half1": (mz["idx"], mz["half1"]),
               "model_gradient_half2": (mz["idx"], mz["half2"])}
    rows = []
    for src, (idx, V) in sources.items():
        seq = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx]); types = sites.type.values[idx]
        for mname, spec in CANONICAL.items():
            ri = [names.index(r) for r in spec["rbps"]]
            pats = [spec["pattern"]] + composition_controls(spec["pattern"])
            C = contrasts(V[:, ri].astype(np.float64), seq, types, pats)  # [1 + controls, len(ri)]
            for j, r in enumerate(spec["rbps"]):
                real, ctrl = C[0, j], C[1:, j]; ctrl = ctrl[np.isfinite(ctrl)]
                rows.append(dict(source=src, motif=mname, rbp=r, contrast=float(real), n_controls=len(ctrl),
                                 control_mean=float(ctrl.mean()), control_sd=float(ctrl.std()),
                                 control_z=float((real - ctrl.mean()) / (ctrl.std() + 1e-12)),
                                 control_share_at_least=float((ctrl >= real).mean())))
        print(src, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "contrast.tsv", sep="\t", index=False)
    pv = df.pivot_table(index=["motif", "rbp"], columns="source", values=["contrast", "control_z"])
    pd.set_option("display.width", 250)
    print(pv.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
