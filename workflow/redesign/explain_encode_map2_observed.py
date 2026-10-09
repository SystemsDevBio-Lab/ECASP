#!/usr/bin/env python3
"""MAP2 canonical donor (chr2:209,696,350, the 3' end of the large exon of high-molecular-weight MAP2) in our own
embryo long-read data: is its usage neuron-specific, does it follow NOVA1 expression across cell types, and how does the
model's deviation part behave there. Complements explain_encode_map2.py (ENCODE has no MAP2 coverage).

1. Observed usage (reads using the donor / reads spanning it) per system and per cell type; neuron versus all other
   cell types (Fisher exact test on pooled reads).
2. Across training cell types with >= 30 spanning reads: Spearman correlation of observed usage with each RBP's
   cell-type z-score; rank of NOVA1 among the 356 (by correlation, both directions reported) and a permutation p-value
   (cell-type labels shuffled, 10,000 times).
3. Model: centred deviation of the canonical donor (stored reference features, 20 fold-0 seeds; chr2 never trained on),
   per system, and its read-weighted correlation with the observed logit deviation over covered training cell types.
   The usage-scale predictions of case_map2.json (average part plus deviation) are quoted for comparison.
Output: R2/explain/encode_kd/map2_observed.json
Usage: python -I explain_encode_map2_observed.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, R2, MIN_MEAN  # noqa: E402
from attrib_lib import standardized_features, load_film, site_h, g_values  # noqa: E402

OUT = R2 / "explain/encode_kd"
GENE, CHROM, DONOR = "ENSG00000078018", "chr2", 209696350


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    nct = len(ct); train_ct = ~ct.held_out.values; sysn = ct.system.values
    k = int(np.nonzero((sites.chrom.values == CHROM) & (sites.pos.values == DONOR) & (sites.type.values == "donor"))[0][0])
    r, n = R[k].astype(np.float64), N[k].astype(np.float64)
    res = {"site_index": k, "pooled": dict(reads_using=float(r.sum()), reads_spanning=float(n.sum()), usage=float(r.sum() / n.sum()))}
    res["by_system"] = {s: dict(reads_using=float(r[sysn == s].sum()), reads_spanning=float(n[sysn == s].sum()),
                                usage=float(r[sysn == s].sum() / max(n[sysn == s].sum(), 1))) for s in sorted(set(sysn))}
    neu = sysn == "neuron"
    tab = [[r[neu].sum(), n[neu].sum() - r[neu].sum()], [r[~neu].sum(), n[~neu].sum() - r[~neu].sum()]]
    odds, p = fisher_exact(tab)
    res["neuron_vs_rest"] = dict(odds_ratio=float(odds), fisher_p=float(p))
    # neighbouring MAP2 sites for context
    nb = np.nonzero((sites.gene.values == GENE) & (np.abs(sites.pos.values - DONOR) < 5000))[0]
    res["neighbour_sites"] = [dict(type=sites.type.values[i], pos=int(sites.pos.values[i]), reads_spanning=float(N[i].sum()),
                                   usage=float(R[i].sum() / max(N[i].sum(), 1))) for i in nb]

    # 2. correlation with RBP expression across covered training cell types
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); Z = e["z"][:nct].astype(np.float64)
    cov = train_ct & (n >= MIN_MEAN); u = r[cov] / n[cov]
    rz = np.apply_along_axis(rankdata, 0, Z[cov]); ru = rankdata(u)
    def sp_all(ruv):
        a = ruv - ruv.mean(); B = rz - rz.mean(0)
        return a @ B / np.sqrt((a ** 2).sum() * (B ** 2).sum(0))
    rho = sp_all(ru); nova = rbp.index("NOVA1")
    rng = np.random.default_rng(0)
    perm = np.array([sp_all(rng.permutation(ru))[nova] for _ in range(10000)])
    res["rbp_correlation"] = dict(
        covered_training_cell_types=int(cov.sum()), systems_covered=sorted(set(sysn[cov])),
        nova1_spearman=float(rho[nova]), nova1_rank_positive=int((rho > rho[nova]).sum() + 1),
        nova1_rank_abs=int((np.abs(rho) > abs(rho[nova])).sum() + 1),
        nova1_permutation_p_two_sided=float((np.abs(perm) >= abs(rho[nova])).mean()),
        top5_positive=[(rbp[i], round(float(rho[i]), 3)) for i in np.argsort(-rho)[:5]],
        top5_negative=[(rbp[i], round(float(rho[i]), 3)) for i in np.argsort(rho)[:5]],
        median_abs_spearman_all_rbps=float(np.median(np.abs(rho))))

    # 3. model deviation at the canonical donor
    Fs = standardized_features(F, sites, 0)
    Dc = []
    for seed in range(1, 21):
        m = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], nct, n_sys, sys_idx, dev)
        D = (site_h(m, Fs, np.array([k]), dev) @ g_values(m, X_cond, dev).T)[0]
        Dc.append(D - D[cov].mean())
    Dc = np.mean(Dc, 0)
    L = logit_u(r, n); obs_dev = L - L[cov].mean()
    w = n[cov] / (n[cov] + 50.0)
    def wcorr(a, b, w):
        a = a - (w * a).sum() / w.sum(); b = b - (w * b).sum() / w.sum()
        return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))
    res["model_deviation"] = dict(
        predicted_centred_deviation_by_system={s: float(Dc[sysn == s].mean()) for s in sorted(set(sysn))},
        predicted_centred_deviation_sd_over_cell_types=float(Dc.std()),
        observed_logit_deviation_sd_over_covered_types=float(obs_dev[cov].std()),
        read_weighted_corr_pred_vs_observed_deviation=wcorr(Dc[cov], obs_dev[cov], w))
    prior = json.loads((R2 / "case_map2.json").read_text())
    res["case_map2_predicted_canonical_usage_by_system"] = {s: v["canonical_ref"] for s, v in prior["predicted_usage_by_system"].items()}
    (OUT / "map2_observed.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
