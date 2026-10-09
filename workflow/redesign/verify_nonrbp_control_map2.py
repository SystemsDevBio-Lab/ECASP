#!/usr/bin/env python3
"""Independent check of the MAP2 numbers of explain_nonrbp_map2.py (RBP and twin panels, fold-0 seeds 1-20).

Does not use attrib_lib: integrated gradients by autograd through the full Deviation forward, path over the whole
condition matrix from the mean training condition (Gauss-Legendre quadrature, 48 nodes), on the quantity
Q = mean over neuron cell types of the centred (over all training cell types) deviation of the cryptic donor,
for the alternative sequence and for the variant effect (alternative minus reference). Also the local gradient of the
centred variant effect at each neuron cell type w.r.t. its own condition row (system entries), for the mode score.
Condition matrices rebuilt here from the npz files. Output: round2/explain/verify/verify_nonrbp_control_map2.json
Usage: python verify_nonrbp_control_map2.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS, R2  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

OUT = R2 / "explain/verify"
CHROM, VPOS, ALT, CRY = "chr2", 209696351, "T", 209696349


def cond(fname, ct):
    e = np.load(R2 / "condition" / fname, allow_pickle=True)
    conds = list(e["conditions"]); z = e["z"].astype(np.float64); n = len(ct)
    xs = np.stack([z[conds.index("system:" + s)] for s in ct.system.values])
    return np.concatenate([xs, z[:n] - xs], 1), list(e["rbp_names"]), z[conds.index("system:neuron")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    F = np.load(R2 / "embed/site_features.npy", mmap_mode="r").reshape(len(sites), -1)
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    Ff = np.asarray(F[np.nonzero(fit)[0]], dtype=np.float64)
    mu, sd = Ff.mean(0), Ff.std(0) + 1e-6
    systems = sorted(set(ct.system.values)); sys_idx = np.array([systems.index(s) for s in ct.system.values])
    train = ~ct.held_out.values.astype(bool); neu = np.nonzero(ct.system.values == "neuron")[0]
    g = Genome({CHROM})
    wr = g.windows([CHROM], [CRY], ["+"])[0].copy()
    ref_base = "ACGTN"[wr[VPOS - CRY + WIN]]
    wa = wr.copy(); wa[VPOS - CRY + WIN] = "ACGT".index(ALT)
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([wr, wa]), device=dev)).float()
    nodes, wts = np.polynomial.legendre.leggauss(48); nodes = (nodes + 1) / 2; wts = wts / 2
    tr_t = torch.as_tensor(train, device=dev); neu_t = torch.as_tensor(neu, device=dev)
    out = {"ref_base_at_variant": ref_base}
    keep = {}
    for p, fname in (("rbp", "rbp_expression.npz"), ("twin", "ctrl_twin.npz")):
        Xn, names, zneu = cond(fname, ct); ng = len(names)
        X = torch.as_tensor(Xn, device=dev, dtype=torch.float32); b = X[tr_t].mean(0, keepdim=True)
        A_dev, A_eff, sign_neg, Qtot, compl = [], [], [], [], []
        for seed in range(1, 21):
            m = Deviation("film", 384, X.shape[1], n, len(systems), sys_idx).to(dev)
            m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", map_location=dev)); m.eval()

            def Q(Xp):
                D = m(feats, Xp); Dc = D - D[:, tr_t].mean(1, keepdim=True)
                q = Dc[:, neu_t].mean(1)
                return q[1], q[1] - q[0]
            ig1 = torch.zeros_like(X, dtype=torch.float64); ig2 = torch.zeros_like(ig1)
            for t, w in zip(nodes, wts):
                Xp = (b + float(t) * (X - b)).detach().requires_grad_(True)
                q1, q2 = Q(Xp)
                g1, = torch.autograd.grad(q1, Xp, retain_graph=True); g2, = torch.autograd.grad(q2, Xp)
                ig1 += float(w) * g1.double(); ig2 += float(w) * g2.double()
            ig1 = (ig1 * (X - b).double()).sum(0).cpu().numpy(); ig2 = (ig2 * (X - b).double()).sum(0).cpu().numpy()
            with torch.no_grad():
                q1, q2 = Q(X); q1b, q2b = Q(b.expand_as(X))
            compl.append(max(abs(ig1.sum() - float(q1 - q1b)), abs(ig2.sum() - float(q2 - q2b))))
            Qtot.append(float(q2))
            A_dev.append(ig1[:ng] + ig1[ng:]); A_eff.append(ig2[:ng] + ig2[ng:])
            # local gradient of the centred variant effect at neuron c w.r.t. its own row (system entries)
            Xg = X.clone().requires_grad_(True)
            D = m(feats, Xg); Dc = D - D[:, tr_t].mean(1, keepdim=True); eff = Dc[1] - Dc[0]
            rows = []
            for c in neu:
                gr, = torch.autograd.grad(eff[c], Xg, retain_graph=True); rows.append(gr[c, :ng].cpu().numpy())
            sign_neg.append(np.array(rows))
        A_dev, A_eff, G = np.array(A_dev), np.array(A_eff), np.concatenate(sign_neg)
        keep[p] = A_eff
        res = {"completeness_max_abs": float(max(compl)), "variant_effect_total_mean": float(np.mean(Qtot)),
               "variant_effect_total_negative_seeds": int((np.array(Qtot) < 0).sum())}
        for nm, A in (("ig_cryptic_deviation", A_dev), ("ig_variant_effect", A_eff)):
            mA = A.mean(0); h1, h2 = A[:10].mean(0), A[10:].mean(0)
            ordm = np.argsort(-np.abs(mA))
            r = {"half_spearman": float(spearmanr(h1, h2)[0]), "half_spearman_abs": float(spearmanr(np.abs(h1), np.abs(h2))[0]),
                 "top10_by_magnitude": [(names[i], round(float(mA[i]), 5), round(float(zneu[i]), 2)) for i in ordm[:10]],
                 "frac_abs_z_ge2_panel": float((np.abs(zneu) >= 2).mean()), "frac_z_ge2_panel": float((zneu >= 2).mean()),
                 "frac_abs_z_ge2_top10_mag": float((np.abs(zneu[ordm[:10]]) >= 2).mean()),
                 "spearman_absA_vs_absz": float(spearmanr(np.abs(mA), np.abs(zneu))[0])}
            j = names.index("NOVA1") if p == "rbp" else names.index("DPYSL4")
            r["focus_gene"] = names[j]
            r["focus_signed_rank_desc"] = int((mA > mA[j]).sum() + 1)
            r["focus_mag_rank"] = int((np.abs(mA) > abs(mA[j])).sum() + 1)
            r["focus_mag_rank_halves"] = [int((np.abs(h) > abs(h[j])).sum() + 1) for h in (h1, h2)]
            r["focus_value"] = float(mA[j]); r["focus_negative_seeds"] = int((A[:, j] < 0).sum())
            r["focus_share_of_abs_total"] = float(abs(mA[j]) / np.abs(mA).sum())
            r["focus_mag_rank_per_seed"] = [int((np.abs(x) > abs(x[j])).sum() + 1) for x in A]
            r["top_abs_z_genes"] = [(names[i], round(float(zneu[i]), 2)) for i in np.argsort(-np.abs(zneu))[:12]]
            r["focus_abs_z_rank"] = int((np.abs(zneu) > abs(zneu[j])).sum() + 1)
            res[nm] = r
        mode = ((G > 0) & (zneu[None] > 0)).mean(0) - ((G < 0) & (zneu[None] < 0)).mean(0)
        if p == "rbp":
            j = names.index("NOVA1")
            res["mode_nova1"] = float(mode[j]); res["mode_nova1_rank"] = int((mode > mode[j]).sum() + 1)
            res["nova1_frac_grad_negative"] = float((G[:, j] < 0).mean())
            # how many genes have a consistent gradient sign (>= 0.9 of seed x neuron cases share a sign)?
            cons = np.maximum((G > 0).mean(0), (G < 0).mean(0))
            res["n_genes_consistent_sign_ge_0_9"] = int((cons >= 0.9).sum()); res["n_genes_consistent_sign_ge_0_8"] = int((cons >= 0.8).sum())
            res["nova1_consistency"] = float(cons[j])
            top_cons = np.argsort(-cons)[:10]
            res["top_consistent_sign"] = [(names[i], round(float(cons[i]), 3), round(float(zneu[i]), 2), round(float(np.sign(G[:, i]).mean()), 2)) for i in top_cons]
            res["mode_max"] = float(mode.max())
        out[p] = res
        print(p, json.dumps(res, indent=1), flush=True)
    A, T = keep["rbp"], keep["twin"]
    out["rbp_vs_twin_variant_effect"] = {"full": float(spearmanr(A.mean(0), T.mean(0))[0]),
                                         "rbp_h1_vs_twin_h2": float(spearmanr(A[:10].mean(0), T[10:].mean(0))[0]),
                                         "same_seed_mean": float(np.mean([spearmanr(A[s], T[s])[0] for s in range(20)])),
                                         "diff_seed_mean": float(np.mean([spearmanr(A[s], T[(s + 1) % 20])[0] for s in range(20)]))}
    print(out["rbp_vs_twin_variant_effect"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_nonrbp_control_map2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
