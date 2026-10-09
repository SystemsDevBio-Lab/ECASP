#!/usr/bin/env python3
"""Which genes of each condition panel get the largest attributions in neurons? (RBP panel versus non-RBP panels)

Models: fold-0 FiLM deviation parts of each panel (seeds 1-20, tag _ctrl_<panel>; chr2/chr13/chr20 never in training).
Panels: rbp, matched1-3, topvar, random (explain_nonrbp_build.py) and twin (explain_nonrbp_build2.py: gene j of the twin
panel is the non-RBP gene whose expression over training cell types best matches RBP j, so the two panels can be
aligned gene by gene).
Sites: fold-0 held-out alternative sites (chr2, chr13, chr20; pooled usage over training cell types within
[0.02, 0.98]; >= 2 training cell types with >= 30 spanning reads; >= 2 training cell types with >= 150 spanning reads),
covered (>= 150 spanning reads) in at least one neuron cell type.
Attribution: integrated gradients over the condition vector from the mean training-cell-type condition (attrib_lib,
32 steps), centred over the covered training cell types of each site, so that a site's attributions sum to its centred
deviation; a gene's attribution = its system entry + its cell-type-minus-system entry. Summaries over the covered
(site, neuron cell type) pairs: mean absolute attribution per gene and mean signed attribution per gene.
Neural relevance of a gene: its standardized expression in the neuron system (z of the "system:neuron" row, same
standardization as the condition vector); "neuron-enriched" = z >= 2.
Output: round2/explain/nonrbp_control/attrib_neuron.json and attrib_neuron_per_seed.npz ("<panel>|abs", "<panel>|signed"). Usage: python explain_nonrbp_attrib.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, FOLDS, R2, EPS, MIN_EVAL, MIN_MEAN  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, ig_matrices, g_values, rbp_level  # noqa: E402

OUT = R2 / "explain/nonrbp_control"
PANELS = {"rbp": "rbp_expression.npz", **{p: f"ctrl_{p}.npz" for p in ["matched1", "matched2", "matched3", "topvar", "random", "twin"]}}
NEURAL_RBPS = ["NOVA1", "NOVA2", "ELAVL2", "ELAVL3", "ELAVL4", "SRRM3", "SRRM4", "CELF3", "CELF4", "CELF5", "RBFOX1",
               "RBFOX3", "PTBP2", "KHDRBS2", "KHDRBS3"]


def cond_matrix(path, ct):
    """X_cond exactly as round2_train.load builds it: [system z, cell-type z minus system z]."""
    e = np.load(path, allow_pickle=True); conds = list(e["conditions"]); z = e["z"]; n = len(ct)
    x_ct = z[:n]; x_sys = np.stack([z[conds.index(f"system:{s}")] for s in ct.system.values])
    return np.concatenate([x_sys, x_ct - x_sys], 1).astype(np.float32), e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=32); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_rbp, sys_idx, n_sys = load()
    n = len(ct); train = ~ct.held_out.values.astype(bool); neuron = np.nonzero(ct.system.values == "neuron")[0]
    Fs = standardized_features(F, sites, 0)
    split, chrom = sites.split.values, sites.chrom.values
    ev = (split == "train") & np.isin(chrom, FOLDS[0])
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    pooled = (R * train[None]).sum(1) / np.maximum((N * train[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    cov = N >= MIN_EVAL; covt = cov & train[None]
    sel = ev & alt & (covm.sum(1) >= 2) & (covt.sum(1) >= 2) & cov[:, neuron].any(1)
    idx = np.nonzero(sel)[0]
    print(f"fold-0 held-out alternative sites covered in a neuron cell type: {len(idx)}; covered (site, neuron) pairs {int(cov[idx][:, neuron].sum())}")
    Wc = torch.as_tensor(covt[idx] / covt[idx].sum(1, keepdims=True), device=dev, dtype=torch.float32)  # [S, C]
    Mn = torch.as_tensor(cov[idx][:, neuron], device=dev, dtype=torch.float32)  # [S, n_neuron]
    res = {"n_sites": int(len(idx)), "n_pairs": int(cov[idx][:, neuron].sum()), "panels": {}}
    keep_seed = {}
    for p, fname in PANELS.items():
        X, e = cond_matrix(R2 / "condition" / fname, ct)
        if p == "rbp":
            assert np.abs(X - X_rbp).max() == 0
        names = list(e["rbp_names"]); ng = len(names)
        conds = list(e["conditions"]); zneu = e["z"][conds.index("system:neuron")].astype(np.float64)
        base = X[train].mean(0)
        dx = np.abs(X[neuron] - base)  # input deviation in neuron cell types
        input_dev = rbp_level(dx, ng).mean(0)
        absA, sgnA, compl = [], [], []
        for seed in range(1, args.seeds + 1):
            model = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", F.shape[1], X.shape[1], n, n_sys, sys_idx, dev)
            H = torch.as_tensor(site_h(model, Fs, idx, dev), device=dev, dtype=torch.float32)  # [S, 33]
            M = torch.as_tensor(ig_matrices(model, X, base, dev, steps=args.steps), device=dev, dtype=torch.float32)  # [C, 33, d]
            G = torch.as_tensor(g_values(model, X, dev), device=dev, dtype=torch.float32)  # [C, 33]
            sa = torch.zeros(ng, device=dev, dtype=torch.float64); ss = torch.zeros_like(sa); err = 0.0
            for s0 in range(0, len(idx), 256):
                h = H[s0:s0 + 256]; w = Wc[s0:s0 + 256]; mk = Mn[s0:s0 + 256]
                P = torch.einsum("ik,ckr->icr", h, M)  # [B, C, d]
                Pbar = torch.einsum("ic,icr->ir", w, P)
                A = P[:, neuron] - Pbar[:, None]  # [B, n_neuron, d]
                Ag = A[..., :ng] + A[..., ng:]
                sa += (Ag.abs() * mk[..., None]).sum((0, 1)).double(); ss += (Ag * mk[..., None]).sum((0, 1)).double()
                D = h @ G.T; Dc = D - (D * w).sum(1, keepdim=True)
                err = max(err, float(((A.sum(-1) - Dc[:, neuron]).abs() * mk).max()))
            npair = float(Mn.sum())
            absA.append((sa / npair).cpu().numpy()); sgnA.append((ss / npair).cpu().numpy()); compl.append(err)
            del M, P
        absA, sgnA = np.array(absA), np.array(sgnA)
        keep_seed[p] = (absA, sgnA)
        mA, mS = absA.mean(0), sgnA.mean(0)
        S = args.seeds
        pair_sp = [spearmanr(absA[a], absA[b])[0] for a in range(S) for b in range(a + 1, S)]
        pair_sp_s = [spearmanr(sgnA[a], sgnA[b])[0] for a in range(S) for b in range(a + 1, S)]
        h1, h2 = absA[:S // 2].mean(0), absA[S // 2:].mean(0)
        h1s, h2s = sgnA[:S // 2].mean(0), sgnA[S // 2:].mean(0)
        order = np.argsort(-mA); top20 = order[:20]
        enriched = zneu >= 2
        ent = dict(
            completeness_max_abs_error=float(max(compl)),
            mean_abs_attribution_total=float(mA.sum()),
            share_of_abs_attribution_top10_genes=float(mA[order[:10]].sum() / mA.sum()),
            seed_pairwise_spearman_abs_mean=float(np.mean(pair_sp)), seed_pairwise_spearman_signed_mean=float(np.mean(pair_sp_s)),
            half_ensemble_spearman_abs=float(spearmanr(h1, h2)[0]), half_ensemble_spearman_signed=float(spearmanr(h1s, h2s)[0]),
            top10_overlap_between_halves=int(len(set(np.argsort(-h1)[:10]) & set(np.argsort(-h2)[:10]))),
            spearman_abs_attribution_vs_neuron_z=float(spearmanr(mA, zneu)[0]),
            spearman_abs_attribution_vs_abs_neuron_z=float(spearmanr(mA, np.abs(zneu))[0]),
            spearman_abs_attribution_vs_input_deviation=float(spearmanr(mA, input_dev)[0]),
            spearman_signed_attribution_vs_neuron_z=float(spearmanr(mS, zneu)[0]),
            neuron_enriched_fraction_in_panel=float(enriched.mean()),
            neuron_enriched_fraction_in_top20=float(enriched[top20].mean()),
            top20=[dict(gene=names[i], mean_abs=float(mA[i]), mean_signed=float(mS[i]), neuron_z=float(zneu[i]),
                        neuron_z_rank_in_panel=int((zneu > zneu[i]).sum() + 1)) for i in top20],
            top10_neuron_enriched_genes_of_panel=[names[i] for i in np.argsort(-zneu)[:10]],
            rank_of_top10_neuron_enriched_genes=[int(np.nonzero(order == i)[0][0]) + 1 for i in np.argsort(-zneu)[:10]],
            per_gene=dict(gene=names, mean_abs=mA.tolist(), mean_signed=mS.tolist(), neuron_z=zneu.tolist(), input_deviation=input_dev.tolist()))
        if p == "rbp":
            ent["neural_rbp_ranks_abs"] = {r: int(np.nonzero(order == names.index(r))[0][0]) + 1 for r in NEURAL_RBPS if r in names}
            ent["neural_rbp_neuron_z"] = {r: float(zneu[names.index(r)]) for r in NEURAL_RBPS if r in names}
        res["panels"][p] = ent
        print(f"\n== {p}: completeness err {ent['completeness_max_abs_error']:.4f}; total mean|A| {ent['mean_abs_attribution_total']:.4f}; "
              f"top-10 share {ent['share_of_abs_attribution_top10_genes']:.3f}")
        print(f"   seed-pair Spearman |A| {ent['seed_pairwise_spearman_abs_mean']:.3f} signed {ent['seed_pairwise_spearman_signed_mean']:.3f}; "
              f"half-ensemble |A| {ent['half_ensemble_spearman_abs']:.3f} signed {ent['half_ensemble_spearman_signed']:.3f}; top10 overlap {ent['top10_overlap_between_halves']}")
        print(f"   Spearman |A| vs neuron z {ent['spearman_abs_attribution_vs_neuron_z']:.3f}, vs |neuron z| {ent['spearman_abs_attribution_vs_abs_neuron_z']:.3f}, "
              f"vs input deviation {ent['spearman_abs_attribution_vs_input_deviation']:.3f}; signed vs neuron z {ent['spearman_signed_attribution_vs_neuron_z']:.3f}")
        print(f"   neuron-enriched (z>=2): panel {ent['neuron_enriched_fraction_in_panel']:.3f}, top-20 {ent['neuron_enriched_fraction_in_top20']:.3f}")
        print("   top 20:", ", ".join(f"{d['gene']}({d['neuron_z']:+.1f})" for d in ent["top20"]))
        print("   most neuron-enriched genes of panel and their attribution rank:", list(zip(ent["top10_neuron_enriched_genes_of_panel"], ent["rank_of_top10_neuron_enriched_genes"])))
        if p == "rbp":
            print("   neural RBP ranks:", ent["neural_rbp_ranks_abs"])
    # RBP versus twin panel, aligned gene by gene (twin j = expression twin of RBP j)
    if "twin" in keep_seed:
        (ra, rs), (ta, ts) = keep_seed["rbp"], keep_seed["twin"]; S = len(ra); hS = S // 2
        tw = dict(spearman_abs_rbp_vs_twin_full=float(spearmanr(ra.mean(0), ta.mean(0))[0]),
                  spearman_signed_rbp_vs_twin_full=float(spearmanr(rs.mean(0), ts.mean(0))[0]),
                  spearman_abs_rbp_half1_vs_twin_half2=float(spearmanr(ra[:hS].mean(0), ta[hS:].mean(0))[0]),
                  spearman_abs_rbp_half1_vs_rbp_half2=float(spearmanr(ra[:hS].mean(0), ra[hS:].mean(0))[0]),
                  spearman_signed_rbp_half1_vs_twin_half2=float(spearmanr(rs[:hS].mean(0), ts[hS:].mean(0))[0]),
                  spearman_signed_rbp_half1_vs_rbp_half2=float(spearmanr(rs[:hS].mean(0), rs[hS:].mean(0))[0]))
        e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rb = list(e["rbp_names"])
        et = np.load(R2 / "condition/ctrl_twin.npz", allow_pickle=True); tn = list(et["rbp_names"])
        oa, ot = np.argsort(-ra.mean(0)), np.argsort(-ta.mean(0))
        tw["neural_rbps_and_twins"] = {r: dict(twin=tn[rb.index(r)], rbp_rank=int(np.nonzero(oa == rb.index(r))[0][0]) + 1,
                                               twin_rank=int(np.nonzero(ot == rb.index(r))[0][0]) + 1) for r in NEURAL_RBPS if r in rb}
        res["rbp_vs_twin"] = tw
        print("\nRBP vs twin panel (aligned):", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in tw.items()}))
    (OUT / "attrib_neuron.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "attrib_neuron_per_seed.npz", **{f"{p}|{k}": a for p, (ab, sg) in keep_seed.items() for k, a in (("abs", ab), ("signed", sg))})


if __name__ == "__main__":
    main()
