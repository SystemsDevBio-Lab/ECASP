#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T with RBP versus non-RBP condition panels: same prediction? equally "convincing" neuron
attributions?

Models: fold-0 FiLM deviation parts of each panel (rbp, matched1-3, topvar, random, twin; seeds 1-20, tag
_ctrl_<panel>; chr2 never in training; the RBP panel's runs are bit-identical to the earlier _v2 runs), and the fold-0 average part refitted here with the recipe of
case_map2_ensemble.py (usage scale only).
Sites (features from sequence, fold-0 standardization): cryptic donor 209,696,349 on the reference and alternative
sequence; canonical donor 209,696,350 on the reference sequence.
Per panel and seed:
  prediction   centred deviation (over all training cell types) of the cryptic donor on the alternative sequence, and
               predicted cryptic-donor usage gain (alternative minus reference) per system
  attribution  (a) integrated gradients (attrib_lib, 32 steps, base = mean training condition) of the cryptic donor's
                   centred deviation (alternative sequence) averaged over the 10 neuron cell types (the quantity of
                   case_map2_ensemble.py)
               (b) the same for the variant effect on that deviation (alternative minus reference sequence)
               (c) manuscript-style score for (b): local gradient with respect to the system entry of each gene at each
                   neuron cell type x the gene's standardized expression in the neuron system ("system:neuron" z),
                   averaged over the neuron cell types; and the contribution-mode score
                   p(gradient > 0, input > 0) - p(gradient < 0, input < 0) over (seed, neuron cell type)
Gene-level = system entry + cell-type-minus-system entry. Stability: Spearman between the averages over seeds 1-10 and
seeds 11-20. Neural relevance: Spearman over genes between |attribution| and the neuron-system z; fraction of the top
10 genes with neuron-system z >= 2.
Output: round2/explain/nonrbp_control/map2.json and map2_per_seed.npz (per-seed gene attributions, "<panel>|<kind>"). Usage: python explain_nonrbp_map2.py --gpu 1
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, FOLDS, R2, MIN_MEAN  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
from attrib_lib import load_film, ig_matrices, g_values, local_jacobian, rbp_level  # noqa: E402
from explain_nonrbp_attrib import cond_matrix, PANELS, NEURAL_RBPS  # noqa: E402

OUT = R2 / "explain/nonrbp_control"
CHROM, VPOS, ALT, DONOR, CRYPTIC = "chr2", 209696351, "T", 209696350, 209696349


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=32); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; torch.manual_seed(0)
    sites, ct, R, N, Rc, Nc, F, X_rbp, sys_idx, n_sys = load()
    n = len(ct); train = ~ct.held_out.values.astype(bool); sysn = ct.system.values
    neuron = np.nonzero(sysn == "neuron")[0]; other = np.nonzero(sysn != "neuron")[0]
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    Xa = torch.as_tensor((F[use] - mu) / sd, device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()

    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    with torch.no_grad():
        feats = trunk(torch.as_tensor(np.stack([win(CRYPTIC, False), win(CRYPTIC, True), win(DONOR, False)]), device=dev)).float()
        a_avg = avg(feats)[:, 0].cpu().numpy()
    # sanity: canonical donor features from sequence vs the stored site features
    k_can = np.nonzero((sites.chrom.values == CHROM) & (sites.pos.values == DONOR))[0]
    feat_check = float(np.abs(feats[2].cpu().numpy() - (F[k_can[0]] - mu) / sd).max()) if len(k_can) else None
    keep = {}
    res = {"average_part_logit": dict(cryptic_ref=float(a_avg[0]), cryptic_alt=float(a_avg[1]), canonical_ref=float(a_avg[2])),
           "canonical_donor_feature_check_max_abs": feat_check, "panels": {}}
    print("feature check (canonical donor, sequence vs stored):", feat_check)
    neu_t = torch.as_tensor(neuron, device=dev); tr_t = torch.as_tensor(train, device=dev)
    for p, fname in PANELS.items():
        X, e = cond_matrix(R2 / "condition" / fname, ct)
        names = list(e["rbp_names"]); ng = len(names)
        zneu = e["z"][list(e["conditions"]).index("system:neuron")].astype(np.float64)
        base = X[train].mean(0)
        dev_alt, gain_sys, IGa, IGd, GXI, grad_sign = [], [], [], [], [], []
        for seed in range(1, args.seeds + 1):
            model = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_ctrl_{p}.pt", F.shape[1], X.shape[1], n, n_sys, sys_idx, dev)
            with torch.no_grad():
                h = model.site(feats); H = torch.cat([h, torch.ones_like(h[:, :1])], 1).double().cpu().numpy()  # [3, 33]
            G = g_values(model, X, dev)  # [C, 33]
            D = H @ G.T; Dc = D - D[:, train].mean(1, keepdims=True)
            U = 1 / (1 + np.exp(-(a_avg[:, None] + Dc)))
            gain = U[1] - U[0]
            dev_alt.append(Dc[1]); gain_sys.append({s: float(gain[sysn == s].mean()) for s in sorted(set(sysn))})
            M = ig_matrices(model, X, base, dev, steps=args.steps)  # [C, 33, d]
            Mc = M[neuron].mean(0) - M[train].mean(0)  # [33, d]
            IGa.append(rbp_level(H[1] @ Mc, ng)); IGd.append(rbp_level((H[1] - H[0]) @ Mc, ng))
            J = local_jacobian(model, X, dev)  # [C, 33, d]
            dH = H[1] - H[0]
            # gradient of the centred variant effect at neuron cell type c with respect to x_c (system entries)
            grad = np.einsum("k,ckr->cr", dH, J[neuron][:, :, :ng]) * np.where(train[neuron], 1 - 1 / train.sum(), 1.0)[:, None]
            GXI.append((grad * zneu[None]).mean(0)); grad_sign.append(np.sign(grad))
        dev_alt, IGa, IGd, GXI = np.array(dev_alt), np.array(IGa), np.array(IGd), np.array(GXI)
        keep[p] = dict(ig_cryptic_deviation=IGa, ig_variant_effect=IGd, grad_x_input_variant_effect=GXI)
        sgn = np.concatenate(grad_sign)  # [(seed, neuron), genes]
        mode = ((sgn > 0) & (zneu[None] > 0)).mean(0) - ((sgn < 0) & (zneu[None] < 0)).mean(0)
        S = args.seeds; hS = S // 2
        sys_names = sorted(set(sysn))
        gain_mean = {s: float(np.mean([gs[s] for gs in gain_sys])) for s in sys_names}
        neu_minus_other = [gs["neuron"] - np.mean([gs[s] for s in sys_names if s != "neuron"]) for gs in gain_sys]
        ent = dict(
            cryptic_alt_centred_deviation_neuron_mean=float(dev_alt[:, neuron].mean()),
            cryptic_alt_centred_deviation_other_mean=float(dev_alt[:, other].mean()),
            cryptic_alt_deviation_neuron_minus_other_per_seed=(dev_alt[:, neuron].mean(1) - dev_alt[:, other].mean(1)).round(4).tolist(),
            cryptic_gain_by_system=gain_mean,
            cryptic_gain_neuron_minus_other_systems=dict(mean=float(np.mean(neu_minus_other)), sd=float(np.std(neu_minus_other, ddof=1))),
            neuron_system_lowest_gain_seeds=int(sum(min(gs, key=gs.get) == "neuron" for gs in gain_sys)))
        for nm, A in (("ig_cryptic_deviation", IGa), ("ig_variant_effect", IGd), ("grad_x_input_variant_effect", GXI)):
            m = A.mean(0); order = np.argsort(-m); ordabs = np.argsort(-np.abs(m))
            h1, h2 = A[:hS].mean(0), A[hS:].mean(0)
            top_seed = [names[int(np.argmax(a))] for a in A]
            sub = dict(
                half_ensemble_spearman=float(spearmanr(h1, h2)[0]),
                half_ensemble_spearman_abs=float(spearmanr(np.abs(h1), np.abs(h2))[0]),
                top10_overlap_between_halves=int(len(set(np.argsort(-h1)[:10]) & set(np.argsort(-h2)[:10]))),
                distinct_top_gene_over_seeds=int(len(set(top_seed))),
                spearman_vs_neuron_z=float(spearmanr(m, zneu)[0]),
                spearman_abs_vs_abs_neuron_z=float(spearmanr(np.abs(m), np.abs(zneu))[0]),
                neuron_enriched_fraction_top10=float((zneu[order[:10]] >= 2).mean()),
                neuron_enriched_fraction_panel=float((zneu >= 2).mean()),
                top10=[dict(gene=names[i], value=float(m[i]), neuron_z=float(zneu[i]), half1_rank=int((h1 > h1[i]).sum() + 1),
                            half2_rank=int((h2 > h2[i]).sum() + 1)) for i in order[:10]],
                top10_by_magnitude=[dict(gene=names[i], value=float(m[i]), neuron_z=float(zneu[i])) for i in ordabs[:10]])
            if p == "rbp":
                sub["nova1_rank"] = int(np.nonzero(order == names.index("NOVA1"))[0][0]) + 1
                sub["nova1_rank_half1"] = int((h1 > h1[names.index("NOVA1")]).sum() + 1)
                sub["nova1_rank_half2"] = int((h2 > h2[names.index("NOVA1")]).sum() + 1)
                sub["nova1_rank_per_seed"] = [int((a > a[names.index("NOVA1")]).sum() + 1) for a in A]
                sub["neural_rbp_ranks"] = {r: int(np.nonzero(order == names.index(r))[0][0]) + 1 for r in NEURAL_RBPS if r in names}
            ent[nm] = sub
        om = np.argsort(-mode)
        ent["contribution_mode_score"] = dict(
            top10=[dict(gene=names[i], score=float(mode[i]), neuron_z=float(zneu[i])) for i in om[:10]],
            spearman_vs_neuron_z=float(spearmanr(mode, zneu)[0]),
            n_genes_with_score_ge_0_9=int((mode >= 0.9).sum()))
        if p == "rbp":
            ent["contribution_mode_score"]["nova1"] = dict(score=float(mode[names.index("NOVA1")]), rank=int((mode > mode[names.index("NOVA1")]).sum() + 1))
            ent["neural_rbp_neuron_z"] = {r: float(zneu[names.index(r)]) for r in NEURAL_RBPS if r in names}
        ent["neuron_z_top10_genes"] = [dict(gene=names[i], neuron_z=float(zneu[i])) for i in np.argsort(-zneu)[:10]]
        res["panels"][p] = ent
        print(f"\n== {p}: cryptic-donor centred deviation (alt) neuron {ent['cryptic_alt_centred_deviation_neuron_mean']:+.4f} other {ent['cryptic_alt_centred_deviation_other_mean']:+.4f}; "
              f"usage gain neuron minus other systems {ent['cryptic_gain_neuron_minus_other_systems']['mean']:+.4f} (sd {ent['cryptic_gain_neuron_minus_other_systems']['sd']:.4f}); "
              f"neuron lowest gain in {ent['neuron_system_lowest_gain_seeds']}/{S} seeds; gain neuron {gain_mean['neuron']:.4f}")
        for nm in ("ig_cryptic_deviation", "ig_variant_effect", "grad_x_input_variant_effect"):
            sub = ent[nm]
            line = (f"   {nm:28s} half Spearman {sub['half_ensemble_spearman']:+.3f} (abs {sub['half_ensemble_spearman_abs']:+.3f}), top10 overlap {sub['top10_overlap_between_halves']}, "
                    f"distinct top genes {sub['distinct_top_gene_over_seeds']}/{S}, Spearman vs neuron z {sub['spearman_vs_neuron_z']:+.3f}, |.| vs |z| {sub['spearman_abs_vs_abs_neuron_z']:+.3f}, "
                    f"enriched top10 {sub['neuron_enriched_fraction_top10']:.1f} (panel {sub['neuron_enriched_fraction_panel']:.3f})")
            if p == "rbp":
                line += f" | NOVA1 rank {sub['nova1_rank']} (halves {sub['nova1_rank_half1']}, {sub['nova1_rank_half2']})"
            print(line)
            print("      top10:", ", ".join(f"{d['gene']}({d['neuron_z']:+.1f};h{d['half1_rank']}/{d['half2_rank']})" for d in sub["top10"]))
        cm = ent["contribution_mode_score"]
        print("   mode score top10:", ", ".join(f"{d['gene']}({d['score']:+.2f};z{d['neuron_z']:+.1f})" for d in cm["top10"]), f"| genes with score >= 0.9: {cm['n_genes_with_score_ge_0_9']}",
              (f"| NOVA1 {cm['nova1']}" if p == "rbp" else ""))
    if "twin" in keep:  # gene j of the twin panel = expression twin of RBP j
        e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rb = list(e["rbp_names"])
        tn = list(np.load(R2 / "condition/ctrl_twin.npz", allow_pickle=True)["rbp_names"]); tw = {}
        for nm in keep["rbp"]:
            A, T = keep["rbp"][nm], keep["twin"][nm]; hS = len(A) // 2
            oa, ot = np.argsort(-A.mean(0)), np.argsort(-T.mean(0)); j = rb.index("NOVA1")
            tw[nm] = dict(spearman_rbp_vs_twin_full=float(spearmanr(A.mean(0), T.mean(0))[0]),
                          spearman_rbp_half1_vs_twin_half2=float(spearmanr(A[:hS].mean(0), T[hS:].mean(0))[0]),
                          spearman_rbp_half1_vs_rbp_half2=float(spearmanr(A[:hS].mean(0), A[hS:].mean(0))[0]),
                          nova1_rank=int(np.nonzero(oa == j)[0][0]) + 1, nova1_twin=tn[j], nova1_twin_rank=int(np.nonzero(ot == j)[0][0]) + 1,
                          twins_of_rbp_top5=[dict(rbp=rb[i], twin=tn[i], twin_rank=int(np.nonzero(ot == i)[0][0]) + 1) for i in oa[:5]])
        res["rbp_vs_twin"] = tw
        print("\nRBP vs twin (aligned gene by gene):", json.dumps(tw, indent=1))
    (OUT / "map2.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "map2_per_seed.npz", **{f"{p}|{nm}": A for p in keep for nm, A in keep[p].items()})


if __name__ == "__main__":
    main()
