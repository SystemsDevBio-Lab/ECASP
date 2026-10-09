#!/usr/bin/env python3
"""Model-level motif grounding per developmental system: the explain_motif_model.py gradient test with the local
gradient averaged over the training cell types of one system at a time (fold-0 seeds 1-20, ensemble mean, normalized
per site). Per system: diagonal specificity of the 127 x 127 motif-by-expression matrices (mean and best motif
percentile over the ten site-type x region combinations, permutation of motif labels), and the RNA-map entries for the
literature motifs (expected direction with p < 0.05; composition-matched control z >= 2 as well).
Output: R2/explain/motif/systems.tsv, systems_canonical.tsv
Usage: python explain_motif_systems.py --gpu 0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attrib_lib import standardized_features, load_film, site_h, local_jacobian, rbp_level  # noqa: E402
from explain_motif_common import OUT, R2, base_data, site_sets, motif_groups, family_mask, diag_tests, canonical_tests  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    b = base_data(); sets = site_sets(b); sites = b["sites"]; ct = b["ct"]; idx = sets["fold0_alt"]; types = sites.type.values[idx]
    nr = len(b["names"]); tr = b["train_ct"]; systems = sorted(set(ct.system.values))
    Fs = standardized_features(b["F"], sites, 0)
    G = {s: 0 for s in systems}
    for seed in range(1, 21):
        m = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, b["X_cond"].shape[1], len(ct), b["n_sys"], b["sys_idx"], dev)
        H = site_h(m, Fs, idx, dev); J = local_jacobian(m, b["X_cond"], dev)
        for s in systems:
            sel = tr & (ct.system.values == s)
            if sel.any():
                G[s] = G[s] + rbp_level(H @ J[sel].mean(0), nr) / 20
        del m; torch.cuda.empty_cache()
    dens = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[idx]).astype(np.float32)
    fam = family_mask(b["mrbps"], dens); groups = motif_groups(dens, types)
    seq = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[idx]); cache = {}
    rows, can = [], []
    for s in systems:
        if isinstance(G[s], int):
            continue
        V = G[s] / (np.sqrt((G[s] ** 2).mean(1, keepdims=True)) + 1e-12)
        res = diag_tests(V[:, b["midx"]], groups, fam, n_perm=2000)
        j = res["joint"]
        rows.append(dict(system=s, n_training_cell_types=int((tr & (ct.system.values == s)).sum()), mean_motif_percentile=j["mean_over_combinations"],
                         null=j["null_mean_over_combinations"], p_mean=j["perm_p_mean_over_combinations"], best_percentile=j["mean_best"], p_best=j["perm_p"]))
        c = canonical_tests(V, seq, types, b["names"], cache).assign(system=s)
        can.append(c[c.expected != 0])
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "systems.tsv", sep="\t", index=False)
    can = pd.concat(can); can["expected_direction"] = (np.sign(can.t) == can.expected) & (can.p < 0.05)
    can["with_control"] = can.expected_direction & (can.expected * can.control_z >= 2)
    can.to_csv(OUT / "systems_canonical.tsv", sep="\t", index=False)
    can = can[can.expected_for_this_rbp]
    print(can.groupby("system")[["expected_direction", "with_control"]].sum().assign(n=can.groupby("system").size()).to_string())
    print(can[can.with_control][["system", "rbp", "type", "region", "t", "control_z"]].to_string(index=False, float_format=lambda x: f"{x:.2g}"))


if __name__ == "__main__":
    main()
