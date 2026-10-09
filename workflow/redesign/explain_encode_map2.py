#!/usr/bin/env python3
"""MAP2 chr2:209,696,351 G>T and the ENCODE knockdown test.

Part A, in-silico knockdown at MAP2 (20 fold-0 FiLM deviation parts; chr2 never in training). Sites: the canonical
donor (209,696,350) and the cryptic donor (209,696,349), each on the reference and the alternative sequence (site
features from the frozen round-1 trunk, as in case_map2.py). For every RBP r of the 356 and every neuron cell type,
lower r's cell-type z-score by 2 SD (variant: the system entry) and recompute the deviation exactly:
dD = [h, 1] . (g(x') - g(x)). Quantities, averaged over neuron cell types:
  cryptic_alt        change of the cryptic donor's logit usage on the alternative allele
  variant_effect     change of the variant's effect at the cryptic donor (alternative minus reference)
An RBP that promotes the cryptic donor gives a negative change when knocked down, so RBPs are ranked by -dD.
Stability: per-seed rank of NOVA1, Spearman correlation of the 356 knockdown effects between seeds 1-10 and 11-20.
For comparison the same quantities in hepatocyte and erythroid cell types (the cell types matched to HepG2 and K562).

Part B, MAP2 in the ENCODE data: every MAP2 skipped-exon and alternative-site event of the knockdown tables (reads,
PSI, dPSI, FDR), with emphasis on events using the canonical donor 209,696,350 (the 3' end of the large exon of
high-molecular-weight MAP2). For significant MAP2 events: the model's in-silico knockdown of the same RBP in the
matched cell types at the event's sites, sign versus the observed dPSI.

Output: R2/explain/encode_kd/map2.json
Usage: python -I explain_encode_map2.py --gpu 0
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
from round2_train import load, FOLDS, R2  # noqa: E402
from attrib_lib import standardized_features, load_film, g_values  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402

OUT = R2 / "explain/encode_kd"
CHROM, VPOS, REF, ALT, DONOR, CRYPTIC = "chr2", 209696351, "G", "T", 209696350, 209696349
MATCH = {"HepG2": ["endoderm_hepatocyte-1", "endoderm_hepatocyte-2"], "K562": ["blood_erythroid", "blood_megakaryocyte"]}
DELTA = 2.0


@torch.no_grad()
def h_of(model, feats):
    h = model.site(feats)
    return torch.cat([h, torch.ones_like(h[:, :1])], 1).double().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    nct = len(ct); train_ct = ~ct.held_out.values
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); rbp = list(e["rbp_names"]); nr = len(rbp)
    lc_tr = e["log_cpm"][:nct][train_ct].astype(np.float64)
    C = np.corrcoef(lc_tr.T)

    # Part A: site features
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    g = Genome({CHROM})
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    def win(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            assert "ACGTN"[w[VPOS - site + WIN]] == REF
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    names = ["canonical_ref", "canonical_alt", "cryptic_ref", "cryptic_alt"]
    W = np.stack([win(DONOR, False), win(DONOR, True), win(CRYPTIC, False), win(CRYPTIC, True)])
    with torch.no_grad():
        feats = trunk(torch.as_tensor(W, device=dev)).float()
    # sanity check: trunk features of the canonical donor (reference) equal the stored, standardized site features
    Fs0 = standardized_features(F, sites, 0)
    can_idx = int(np.nonzero((sites.chrom.values == CHROM) & (sites.pos.values == DONOR) & (sites.type.values == "donor"))[0][0])
    feat_check = float(np.abs(feats[0].cpu().numpy() - Fs0[can_idx]).max())

    cell_sets = {"neuron": list(np.nonzero(ct.system.values == "neuron")[0]),
                 "hepatocyte": [list(ct.cell_type).index(c) for c in MATCH["HepG2"]],
                 "erythroid_megakaryocyte": [list(ct.cell_type).index(c) for c in MATCH["K562"]]}
    all_cells = sorted(set(sum(cell_sets.values(), [])))
    cfg_X, cfg_c, keys = [], [], {}
    for c in all_cells:
        for r in range(nr):
            for mode, col in (("ct", nr + r), ("sys", r)):
                x = X_cond[c].astype(np.float64).copy(); x[col] -= DELTA
                keys[(mode, c, r)] = len(cfg_X); cfg_X.append(x); cfg_c.append(c)
    cfg_X = np.array(cfg_X, np.float32); cfg_c = np.array(cfg_c)
    dD = []  # [seed, 4 sites, configs]
    D0 = []
    for seed in range(1, 21):
        m = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], nct, n_sys, sys_idx, dev)
        H = h_of(m, feats)
        G0 = g_values(m, X_cond, dev); Gk = g_values(m, cfg_X, dev)
        dD.append(H @ (Gk - G0[cfg_c]).T); D0.append(H @ G0.T)
    dD = np.array(dD); D0 = np.array(D0)
    nova = rbp.index("NOVA1")
    resA = {"site_feature_check_max_abs_diff": feat_check, "delta_z": DELTA}
    for set_name, cells in cell_sets.items():
        for mode in ("ct", "sys"):
            K = np.array([[keys[(mode, c, r)] for r in range(nr)] for c in cells])  # [cells, nr]
            E = dD[:, :, K].mean(2)  # [seed, site, nr]
            out = {}
            for q, vec in (("cryptic_alt", E[:, 3]), ("variant_effect", E[:, 3] - E[:, 2]), ("canonical_ref", E[:, 0])):
                score = -vec  # promoting RBP: knockdown lowers usage
                ens = score.mean(0); order = np.argsort(-ens)
                rank = lambda v: int(np.nonzero(np.argsort(-v) == nova)[0][0]) + 1  # noqa: E731
                out[q] = dict(
                    nova1_rank_ensemble=rank(ens), nova1_rank_per_seed=[rank(s) for s in score],
                    nova1_effect_ensemble=float(vec[:, nova].mean()), nova1_effect_seed_sd=float(vec[:, nova].std()),
                    nova1_effect_negative_seeds=int((vec[:, nova] < 0).sum()),
                    median_abs_effect_all_rbps=float(np.median(np.abs(vec.mean(0)))),
                    max_abs_effect_all_rbps=float(np.abs(vec.mean(0)).max()),
                    half_ensemble_spearman=float(spearmanr(score[:10].mean(0), score[10:].mean(0))[0]),
                    mean_pairwise_seed_spearman=float(np.mean([spearmanr(score[a], score[b])[0] for a in range(20) for b in range(a + 1, 20)])),
                    top10_ensemble=[(rbp[i], round(float(vec[:, i].mean()), 4)) for i in order[:10]],
                    bottom5_ensemble=[(rbp[i], round(float(vec[:, i].mean()), 4)) for i in order[-5:]])
            out["nova1_module"] = [rbp[k] for k in np.nonzero(C[nova] >= 0.8)[0]]
            # baseline deviation (no knockdown) of the cryptic donor on the alternative allele, centred over training types
            resA[f"{set_name}_{mode}"] = out
    Dc = D0 - D0[:, :, train_ct].mean(2, keepdims=True)
    resA["baseline_centred_deviation_cryptic_alt"] = {k: float(Dc[:, 3, v].mean()) for k, v in cell_sets.items()}

    # Part B: MAP2 in the ENCODE tables
    X = pd.read_csv(OUT / "experiments.tsv", sep="\t")
    Ese = pd.read_csv(OUT / "events_se.tsv.gz", sep="\t"); Eal = pd.read_csv(OUT / "events_alt.tsv.gz", sep="\t")
    o = np.load(OUT / "obs_se.npz", allow_pickle=True); Ose = pd.DataFrame({k: o[k] for k in o.files})
    o = np.load(OUT / "obs_alt.npz", allow_pickle=True); Oal = pd.DataFrame({k: o[k] for k in o.files})
    resB = {"canonical_donor_site_index": can_idx}
    for nm, O_, E_, cols in (("SE", Ose, Ese, ["cas_acc_site", "cas_don_site", "up_don_site", "dn_acc_site"]),
                             ("ALT", Oal, Eal, ["long_site_site", "short_site_site"])):
        m2 = O_[O_.gene == "MAP2"].copy()
        m2["reads1"] = m2.ijc1 + m2.sjc1; m2["reads2"] = m2.ijc2 + m2.sjc2; m2["dpsi"] = m2.psi1 - m2.psi2
        m2 = m2.merge(E_, on="event").merge(X[["file_index", "target", "cell", "assay"]], on="file_index")
        uses_can = np.zeros(len(m2), bool)
        for c_ in cols:
            uses_can |= m2[c_].values == can_idx
        m2["uses_canonical_donor"] = uses_can
        m2["sig"] = (m2.fdr < 0.05) & (m2.pval < 0.05) & (m2.dpsi.abs() > 0.05) & (m2.reads1 >= 20) & (m2.reads2 >= 20)
        resB[nm] = dict(rows=int(len(m2)), events=int(m2.event.nunique()),
                        rows_with_20_reads_both=int(((m2.reads1 >= 20) & (m2.reads2 >= 20)).sum()),
                        median_reads_control_by_cell=m2.groupby("cell").reads2.median().to_dict(),
                        rows_using_canonical_donor=int(uses_can.sum()),
                        canonical_donor_rows_with_20_reads=int((uses_can & (m2.reads1 >= 20) & (m2.reads2 >= 20)).sum()),
                        significant=[dict(target=r.target, cell=r.cell, assay=r.assay, event=int(r.event), dpsi=round(float(r.dpsi), 3),
                                          fdr=float(r.fdr), reads_kd=float(r.reads1), reads_ctrl=float(r.reads2),
                                          psi_ctrl=round(float(r.psi2), 3), uses_canonical_donor=bool(r.uses_canonical_donor),
                                          **{c_: int(getattr(r, c_)) for c_ in cols}) for r in m2[m2.sig].itertuples()])
        if uses_can.any():
            resB[nm]["canonical_donor_rows"] = [dict(target=r.target, cell=r.cell, dpsi=None if np.isnan(r.dpsi) else round(float(r.dpsi), 3),
                                                     fdr=float(r.fdr), reads_kd=float(r.reads1), reads_ctrl=float(r.reads2))
                                                for r in m2[uses_can].sort_values("fdr").head(15).itertuples()]
    # model sign at significant MAP2 SE events: in-silico knockdown of the same RBP in the matched cell types
    sig = resB["SE"]["significant"]
    if sig:
        rows_ = []
        Fs_all = Fs0  # MAP2 is on chr2 -> fold-0 models
        cells_m = {k: [list(ct.cell_type).index(c) for c in v] for k, v in MATCH.items()}
        for s in sig:
            if s["target"] not in rbp:
                continue
            r = rbp.index(s["target"]); pr = []
            for seed in range(1, 21):
                mdl = load_film(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", 384, X_cond.shape[1], nct, n_sys, sys_idx, dev)
                Hs = h_of(mdl, torch.as_tensor(Fs_all[[s["cas_acc_site"], s["cas_don_site"]]], device=dev)).mean(0)
                cells = cells_m[s["cell"]]
                Xk = X_cond[cells].astype(np.float32).copy(); Xk[:, nr + r] -= DELTA
                pr.append(float((Hs @ (g_values(mdl, Xk, dev) - g_values(mdl, X_cond[cells], dev)).T).mean()))
            rows_.append(dict(target=s["target"], cell=s["cell"], observed_dpsi=s["dpsi"], predicted_dlogit=float(np.mean(pr)),
                              predicted_sign_seed_agreement=float(np.mean(np.sign(pr) == np.sign(np.mean(pr)))),
                              sign_match=bool(np.sign(np.mean(pr)) == np.sign(s["dpsi"]))))
        resB["model_at_significant_SE_events"] = rows_
    res = {"in_silico_knockdown": resA, "encode_map2": resB}
    (OUT / "map2.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
