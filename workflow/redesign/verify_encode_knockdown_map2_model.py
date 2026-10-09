#!/usr/bin/env python3
"""Verifier: MAP2 in-silico knockdown recomputed with the model's own forward pass (not attrib_lib.g_values).

Windows are cut from the FASTA with pysam (not round2_trunk.Genome); the trunk (TrunkFeatures) is reused because it is
the frozen feature extractor itself. For each of the 20 fold-0 seeds: D = model(features, X) for the neuron cell types'
condition vectors, with RBP r's cell-type entry (column 356 + r) or system entry (column r) lowered by 2, minus the
unperturbed D; mean over neuron cell types. Ranks by -effect (rank 1 = knockdown lowers the quantity most).
Output: R2/explain/verify/verify_encode_knockdown_map2_model.json
Usage: python verify_encode_knockdown_map2_model.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS, R2  # noqa: E402
from round2_trunk import TrunkFeatures, WIN  # noqa: E402

FA = "/home1/xyf/data/openspliceai_data/fasta/genome.fa"
VPOS, DONOR, CRY = 209696351, 209696350, 209696349


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); nct = len(ct)
    F = np.load(R2 / "embed/site_features.npy", mmap_mode="r")
    fit = np.nonzero((sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0]))[0]
    Ff = np.asarray(F[fit]).reshape(len(fit), -1).astype(np.float64)
    mu, sd = Ff.mean(0), Ff.std(0) + 1e-6; del Ff
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    conds = list(e["conditions"]); Z = e["z"].astype(np.float32)
    xs = np.stack([Z[conds.index(f"system:{s}")] for s in ct.system.values]); xc = Z[:nct]
    X = np.concatenate([xs, xc - xs], 1).astype(np.float32)
    systems = sorted(set(ct.system.values)); sys_idx = np.array([systems.index(s) for s in ct.system.values])

    fa = pysam.FastaFile(FA); code = {"A": 0, "C": 1, "G": 2, "T": 3}
    def win(p, alt):
        s = fa.fetch("chr2", p - 1 - WIN, p + WIN).upper()
        w = np.array([code.get(ch, 4) for ch in s], np.uint8)
        if alt:
            k = VPOS - p + WIN; assert s[k] == "G", s[k - 3:k + 4]; w[k] = 3
        return w
    ctx = fa.fetch("chr2", DONOR - 6, DONOR + 6).upper()  # 1-based 209,696,345 .. 209,696,356
    W = np.stack([win(DONOR, False), win(DONOR, True), win(CRY, False), win(CRY, True)])
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    with torch.no_grad():
        feats = trunk(torch.as_tensor(W, device=dev)).float()
    k = int(np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == DONOR) & (sites.type.values == "donor"))[0][0])
    stored = (np.asarray(F[k]).reshape(-1) - mu) / sd
    feat_diff = float(np.abs(feats[0].cpu().numpy() - stored).max())

    neu = np.nonzero(ct.system.values == "neuron")[0]
    Xn = torch.as_tensor(X[neu], device=dev)
    nova = rbp.index("NOVA1")
    E = {m: [] for m in ("ct", "sys")}
    for seed in range(1, 21):
        m = Deviation("film", 384, X.shape[1], nct, len(systems), sys_idx).to(dev)
        m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
        with torch.no_grad():
            D0 = m(feats, Xn)  # [4, n_neu]
            for mode, off in (("ct", nr), ("sys", 0)):
                eff = np.zeros((4, nr))
                for r in range(nr):
                    Xk = Xn.clone(); Xk[:, off + r] -= 2.0
                    eff[:, r] = (m(feats, Xk) - D0).mean(1).double().cpu().numpy()
                E[mode].append(eff)
    out = dict(window_check_ref_1based_209696345_356=ctx, trunk_vs_stored_feature_max_abs_diff=feat_diff, n_neuron_types=int(len(neu)))
    for mode in ("ct", "sys"):
        A = np.array(E[mode])  # [seed, 4, nr]
        for q, v in (("cryptic_alt", A[:, 3]), ("variant_effect", A[:, 3] - A[:, 2]), ("canonical_ref", A[:, 0])):
            ens = v.mean(0); score = -ens
            rank = int((score > score[nova]).sum() + 1)
            out[f"{mode}_{q}"] = dict(nova1_rank=rank, nova1_effect=float(ens[nova]), nova1_neg_seeds=int((v[:, nova] < 0).sum()),
                                     max_abs=float(np.abs(ens).max()), median_abs=float(np.median(np.abs(ens))),
                                     half_spearman=float(spearmanr(v[:10].mean(0), v[10:].mean(0))[0]),
                                     top3=[(rbp[i], round(float(ens[i]), 5)) for i in np.argsort(ens)[:3]])
    p = R2 / "explain/verify/verify_encode_knockdown_map2_model.json"; p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
