#!/usr/bin/env python3
"""Motif grounding at MAP2 (chr2:209,696,351 G>T; Fig. 5h-i of the manuscript): is any RBP's gradient at the MAP2
donor tied to that RBP's own motifs around the site, and in particular NOVA1?

Sites: canonical donor 209,696,350 (end of the large MAP2 exon 7, reference allele; an observed site) and the cryptic
donor 209,696,349 (alternative allele, the variant-created site); chr2 is held out from all fold-0 models.
 1. Motif content of the +-400 nt windows (catalog PWMs as in round2_motifs.py; YCAY), reference vs alternative,
    and where MAP2 stands among alternative donors genome-wide.
 2. Data: usage of the canonical donor per cell type and its correlation with NOVA1 expression.
 3. Model (fold-0 FiLM deviation parts, seeds 1-20): local gradient for every RBP (system + cell-type entries) averaged
    over the neuron training cell types (also over all training cell types); per-seed sign and rank of NOVA1; the same
    for the variant effect (alternative minus reference at the cryptic donor), with the manuscript-style grad x input
    and contribution-mode score over neuron cell types.
 4. In-silico motif knockout: for each of the 127 motif RBPs, every hit of its PWMs within +-400 nt (outside +-10 nt
    of the site) is destroyed (the PWM's most informative position set to its least likely base); NOVA additionally
    by YCAY -> YGAY. Controls (20 each): the same number of random positions anywhere in the window, and position-
    matched controls (one random position within 10 nt of each knocked-out position). Grounding at MAP2 would mean
    that destroying r's motifs moves r's gradient more than the controls do (ensemble z, seed consistency) and more
    than it moves most other RBPs' gradients.
Output: R2/explain/motif/map2.json and map2_knockout.tsv
Usage: python explain_motif_map2.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attrib_lib import standardized_features, load_film, local_jacobian, g_values  # noqa: E402
from round2_trunk import Genome, TrunkFeatures, WIN  # noqa: E402
from round2_motifs import read_meme, CAT, REGIONS, REL  # noqa: E402
from explain_motif_common import OUT, R2, FOLDS, REGION_NAMES, base_data, site_sets, kmer_density, save_json  # noqa: E402

CHROM, VPOS, ALT, DONOR, CRYPTIC = "chr2", 209696351, "T", 209696350, 209696349
SEEDS = list(range(1, 21)); N_CTRL = 20; EXCL = 10; HALF = 400


def catalog(names):
    bg = json.load(open(CAT / "background.json")); bgv = np.array([bg["probabilities"][x] for x in "ACGT"])
    pwms = read_meme(CAT / "rbp_motifs.meme"); mc = pd.read_csv(CAT / "motif_catalog.tsv", sep="\t"); owner = {}
    for _, r in mc.iterrows():
        if len(set(str(r.argmax_ppm_sequence_audit_only))) <= 1:
            continue
        for g in json.loads(r.factor_gene_names):
            if g in names:
                owner.setdefault(g, []).append(r.canonical_pwm_id)
    rbps = [g for g in names if g in owner]
    out = {}
    for g in rbps:
        lst = []
        for p in owner[g]:
            m = np.clip(pwms[p], 1e-4, 1); lod = np.log(m / bgv[None])
            lst.append((p, m, lod, lod.min(1).sum() + REL * (lod.max(1).sum() - lod.min(1).sum())))
        out[g] = lst
    return rbps, out


def hits(seq, pwm_list, wmax=None):
    """Hits of any PWM of the RBP in seq (codes): (start, position to mutate = the PWM's most informative position,
    base to put there = its least likely base). With wmax, start positions stop at len(seq) - wmax, exactly as the
    batched scan of round2_motifs.py."""
    L = len(seq); res = []; last = L - (wmax or 1)
    oh = np.zeros((L, 4)); ok = seq < 4; oh[np.nonzero(ok)[0], seq[ok]] = 1
    for p, m, lod, thr in pwm_list:
        w = len(m)
        if w > L:
            continue
        sc = np.array([(oh[i:i + w] * lod).sum() for i in range(L - w + 1)])
        j = int(np.argmax(m.max(1)))
        for i in np.nonzero(sc >= thr)[0]:
            if i <= last:
                res.append((int(i), int(i + j), int(np.argmin(m[j]))))
    return res


def region_density(seq, pwm_list, wmax):
    h = np.zeros(len(seq))
    for i, _, _ in hits(seq, pwm_list, wmax):
        h[i] = 1
    return np.array([h[a:c].mean() for a, c in REGIONS])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0); args = ap.parse_args()
    dev = f"cuda:{args.gpu}"; rng = np.random.default_rng(0)
    b = base_data(); sites = b["sites"]; ct = b["ct"]; names = b["names"]; nr = len(names)
    tr = b["train_ct"]; neuron = tr & (ct.system.values == "neuron")
    row = int(np.nonzero((sites.chrom.values == CHROM) & (sites.pos.values == DONOR))[0][0])
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = b["F"][fit].mean(0), b["F"][fit].std(0) + 1e-6
    Fs = standardized_features(b["F"], sites, 0)
    g = Genome({CHROM}); trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()

    def window(site, alt):
        w = g.windows([CHROM], [site], ["+"])[0].copy()
        if alt:
            w[VPOS - site + WIN] = "ACGT".index(ALT)
        return w
    W = {"canonical_ref": window(DONOR, False), "cryptic_ref": window(CRYPTIC, False), "cryptic_alt": window(CRYPTIC, True)}

    def feats(ws, bs=48):
        out = []
        with torch.no_grad():
            for s in range(0, len(ws), bs):
                out.append(trunk(torch.as_tensor(np.stack(ws[s:s + bs]), device=dev)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)
    base_f = {k: feats([w])[0] for k, w in W.items()}
    check = float(np.abs(base_f["canonical_ref"] - Fs[row]).max())
    print(f"trunk features of the canonical donor vs stored standardized features: max abs difference {check:.2e}", flush=True)
    res = {"feature_check_max_abs_diff": check}

    # ---- 1. motif content
    mrbps, cat = catalog(names)
    WMAX = max(len(m) for lst in cat.values() for _, m, _, _ in lst)
    core = {k: w[WIN - HALF:WIN + HALF + 1] for k, w in W.items()}
    s = lambda a: "".join("ACGTN"[x] for x in a)  # noqa: E731
    res["sequence_-30_+30"] = {k: s(v[HALF - 30:HALF + 31]) for k, v in core.items()}
    res["sequence_-100_+200_canonical_ref"] = s(core["canonical_ref"][HALF - 100:HALF + 201])
    print("sequence -30..+30 (site at index 30):", res["sequence_-30_+30"], flush=True)
    ycay = {k: [int(i - HALF) for i in range(len(v) - 3) if v[i] in (1, 3) and v[i + 1] == 1 and v[i + 2] == 0 and v[i + 3] in (1, 3)] for k, v in core.items()}
    dens_map2 = {k: np.stack([region_density(v, cat[r], WMAX) for r in mrbps]) for k, v in core.items()}  # [127, 5]
    ycay_d = {k: kmer_density(v[None], "YCAY")[0] for k, v in core.items()}
    sets = site_sets(b); di = sets["data"]; di = di[sites.type.values[di] == "donor"]
    Mp = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[di]).astype(np.float32)
    Q = np.asarray(np.load(R2 / "embed/site_seq_400.npy", mmap_mode="r")[di]); Yg = kmer_density(Q, "YCAY")
    pct = lambda vals, x: float((vals < x).mean() + 0.5 * (vals == x).mean())  # noqa: E731
    ni = mrbps.index("NOVA1"); n2 = mrbps.index("NOVA2")
    stored = np.asarray(np.load(R2 / "embed/motif_profiles.npy", mmap_mode="r")[row]).astype(np.float32)
    res["motif_content"] = {
        "YCAY_positions_relative_to_site": ycay,
        "YCAY_density_by_region": {k: dict(zip(REGION_NAMES, v.round(4).tolist())) for k, v in ycay_d.items()},
        "YCAY_percentile_among_alternative_donors": {k: dict(zip(REGION_NAMES, [pct(Yg[:, j], v[j]) for j in range(5)])) for k, v in ycay_d.items()},
        "NOVA1_PWM_density": {k: dict(zip(REGION_NAMES, v[ni].round(4).tolist())) for k, v in dens_map2.items()},
        "NOVA1_PWM_percentile_among_alternative_donors": {k: dict(zip(REGION_NAMES, [pct(Mp[:, ni, j], v[ni, j]) for j in range(5)])) for k, v in dens_map2.items()},
        "NOVA2_PWM_density": {k: dict(zip(REGION_NAMES, v[n2].round(4).tolist())) for k, v in dens_map2.items()},
        "check_canonical_ref_vs_motif_profiles_max_abs_diff": float(np.abs(dens_map2["canonical_ref"] - stored).max()),
        "rbps_whose_hits_change_with_the_variant_at_cryptic_donor": {r: dict(ref=dens_map2["cryptic_ref"][k].round(4).tolist(), alt=dens_map2["cryptic_alt"][k].round(4).tolist())
                                                                     for k, r in enumerate(mrbps) if not np.allclose(dens_map2["cryptic_ref"][k], dens_map2["cryptic_alt"][k])},
        "top_density_percentile_rbps_canonical_ref": sorted([(r, REGION_NAMES[j], pct(Mp[:, k, j], dens_map2["canonical_ref"][k, j]))
                                                             for k, r in enumerate(mrbps) for j in range(5)], key=lambda x: -x[2])[:25],
    }
    print("motif check vs stored profiles:", res["motif_content"]["check_canonical_ref_vs_motif_profiles_max_abs_diff"])
    print("YCAY positions (canonical ref):", ycay["canonical_ref"])
    print("YCAY percentile among alternative donors:", res["motif_content"]["YCAY_percentile_among_alternative_donors"]["canonical_ref"])
    print("NOVA1 PWM percentile:", res["motif_content"]["NOVA1_PWM_percentile_among_alternative_donors"]["canonical_ref"])
    print("hits changed by the variant (cryptic donor):", list(res["motif_content"]["rbps_whose_hits_change_with_the_variant_at_cryptic_donor"]))
    print("densest motifs at MAP2 relative to other donors:", res["motif_content"]["top_density_percentile_rbps_canonical_ref"][:15], flush=True)

    # ---- 2. data
    R, N = b["R"][row], b["N"][row]; zt = b["z"]
    ok = tr & (N >= 30)
    u = np.clip(R / np.maximum(N, 1), 0.02, 0.98); L = np.log(u / (1 - u)); zn = zt[:, names.index("NOVA1")]
    res["data"] = {"pooled_usage_training": float(R[tr].sum() / N[tr].sum()), "training_cell_types_with_30_reads": int(ok.sum()),
                   "training_cell_types_with_150_reads": int((tr & (N >= 150)).sum()),
                   "usage_by_system": {sy: dict(reads_using=float(R[(ct.system.values == sy)].sum()), reads_spanning=float(N[(ct.system.values == sy)].sum()))
                                       for sy in sorted(set(ct.system.values))},
                   "corr_logit_usage_vs_NOVA1_z_ge30reads": dict(pearson=float(pearsonr(L[ok], zn[ok])[0]), p_pearson=float(pearsonr(L[ok], zn[ok])[1]),
                                                                  spearman=float(spearmanr(L[ok], zn[ok])[0]))}
    print("data:", {k: v for k, v in res["data"].items() if k != "usage_by_system"}, flush=True)

    # ---- 3/4. windows for the knockouts
    plan = []  # (site key, label, rbp or None, window)
    for key in ("canonical_ref", "cryptic_alt"):
        w0 = W[key]; c0 = core[key]
        plan.append((key, "reference", None, w0))
        allowed = np.array([i for i in range(2 * HALF + 1) if abs(i - HALF) > EXCL])
        targets = {r: [(pm, base) for _, pm, base in hits(c0, cat[r], WMAX)] for r in mrbps}
        targets["NOVA (YCAY)"] = [(i + 1 + HALF, 2) for i in ycay[key]]  # C of YCAY -> G
        for r, lst in targets.items():
            pos = {}
            for pm, base in lst:
                if abs(pm - HALF) > EXCL and c0[pm] != base:
                    pos[pm] = base
            if not pos:
                continue
            wk = w0.copy()
            for pm, base in pos.items():
                wk[WIN - HALF + pm] = base
            plan.append((key, "knockout", r, wk))
            free = np.setdiff1d(allowed, list(pos))
            for k in range(N_CTRL):  # random positions anywhere in the window
                wc = w0.copy()
                for pm in rng.choice(free, len(pos), replace=False):
                    cur = wc[WIN - HALF + pm]; wc[WIN - HALF + pm] = rng.choice([x for x in range(4) if x != cur])
                plan.append((key, f"control{k}", r, wc))
            for k in range(N_CTRL):  # position-matched: one random position within 10 nt of each knocked-out position
                wc = w0.copy(); used = set(pos)
                for pm in pos:
                    cand = [q for q in range(pm - 10, pm + 11) if 0 <= q <= 2 * HALF and abs(q - HALF) > EXCL and q not in used]
                    if not cand:
                        continue
                    q = int(rng.choice(cand)); used.add(q)
                    cur = wc[WIN - HALF + q]; wc[WIN - HALF + q] = rng.choice([x for x in range(4) if x != cur])
                plan.append((key, f"nearby{k}", r, wc))
    meta = pd.DataFrame([(a, l, r) for a, l, r, _ in plan], columns=["site", "label", "rbp"])
    meta["n_mutated"] = [int((w != W[a]).sum()) for a, _, _, w in plan]
    print(f"windows to score: {len(plan)}", flush=True)
    Fw = feats([w for *_, w in plan])

    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); conds = list(e["conditions"])
    z_neuron_sys = e["z"][conds.index("system:neuron")]
    GN, GA, DN, delta_rows = [], [], [], []
    fv = torch.as_tensor(np.stack([base_f["cryptic_ref"], base_f["cryptic_alt"]]), device=dev)
    for sd_ in SEEDS:
        m = load_film(R2 / f"runs/film_embed_fold0_seed{sd_}_v2.pt", 384, b["X_cond"].shape[1], len(ct), b["n_sys"], b["sys_idx"], dev)
        J = local_jacobian(m, b["X_cond"], dev); Gv = g_values(m, b["X_cond"], dev)
        with torch.no_grad():
            h = m.site(torch.as_tensor(Fw, device=dev)).double().cpu().numpy()
            hv = m.site(fv).double().cpu().numpy()
        H = np.concatenate([h, np.ones((len(h), 1))], 1)
        Jn = J[neuron].mean(0); Ja = J[tr].mean(0)
        GN.append(H @ (Jn[:, :nr] + Jn[:, nr:])); GA.append(H @ (Ja[:, :nr] + Ja[:, nr:]))
        D = H @ Gv.T; Dc = D - D[:, tr].mean(1, keepdims=True); DN.append(Dc[:, neuron].mean(1))
        # variant effect at the cryptic donor: d(D_alt - D_ref)/dx per neuron training cell type
        dh = np.concatenate([hv[1] - hv[0], [0.0]])
        gd = np.einsum("k,ckr->cr", dh, J[neuron]); gd = gd[:, :nr] + gd[:, nr:]   # [neuron cts, 356]
        x_in = b["X_cond"][neuron][:, :nr] + b["X_cond"][neuron][:, nr:]             # cell-type z (system + difference)
        delta_rows.append(dict(seed=sd_, grad=gd.mean(0), mode=((gd > 0) & (x_in > 0)).mean(0) - ((gd < 0) & (x_in < 0)).mean(0),
                               grad_x_sysinput=gd.mean(0) * z_neuron_sys))
        del m; torch.cuda.empty_cache()
    GN, GA, DN = np.stack(GN), np.stack(GA), np.stack(DN)  # [20, windows, 356], [20, windows]
    nova = names.index("NOVA1")

    def rank_desc(v, i):
        return int((v > v[i]).sum() + 1)

    summ = {}
    for key in ("canonical_ref", "cryptic_alt"):
        i0 = int(np.nonzero((meta.site == key) & (meta.label == "reference"))[0][0])
        gn = GN[:, i0]; ga = GA[:, i0]
        summ[key] = dict(
            nova1_gradient_neuron_per_seed=gn[:, nova].tolist(),
            nova1_gradient_neuron_positive_seeds=int((gn[:, nova] > 0).sum()),
            nova1_rank_desc_neuron_per_seed=[rank_desc(x, nova) for x in gn],
            nova1_rank_desc_neuron_ensemble=rank_desc(gn.mean(0), nova),
            nova1_rank_abs_neuron_ensemble=rank_desc(np.abs(gn.mean(0)), nova),
            nova1_gradient_all_positive_seeds=int((ga[:, nova] > 0).sum()),
            half_ensemble_spearman_neuron_gradients=float(spearmanr(gn[:10].mean(0), gn[10:].mean(0))[0]),
            top10_neuron_ensemble=[names[i] for i in np.argsort(-gn.mean(0))[:10]],
            bottom10_neuron_ensemble=[names[i] for i in np.argsort(gn.mean(0))[:10]],
            rbps_same_sign_in_20_of_20_seeds=int(((gn > 0).all(0) | (gn < 0).all(0)).sum()))
        print(key, {k: v for k, v in summ[key].items() if "per_seed" not in k}, flush=True)
    res["model_reference"] = summ
    gd = np.stack([d["grad"] for d in delta_rows]); md = np.stack([d["mode"] for d in delta_rows]); gx = np.stack([d["grad_x_sysinput"] for d in delta_rows])
    res["variant_effect_cryptic_donor_neurons"] = dict(
        nova1_delta_gradient_per_seed=gd[:, nova].tolist(), nova1_positive_seeds=int((gd[:, nova] > 0).sum()),
        nova1_rank_desc_grad_x_input_per_seed=[rank_desc(x, nova) for x in gx], nova1_rank_desc_grad_x_input_ensemble=rank_desc(gx.mean(0), nova),
        nova1_mode_score_per_seed=md[:, nova].tolist(), nova1_mode_score_mean=float(md[:, nova].mean()),
        mode_score_note="when the input (NOVA1 cell-type z) is > 0 in every neuron cell type, the score is the share of positive gradients",
        nova1_input_positive_share=float(((b["X_cond"][neuron][:, nova] + b["X_cond"][neuron][:, nr + nova]) > 0).mean()),
        half_ensemble_spearman_grad_x_input=float(spearmanr(gx[:10].mean(0), gx[10:].mean(0))[0]),
        top10_grad_x_input_ensemble=[names[i] for i in np.argsort(-gx.mean(0))[:10]],
        nova1_z_neuron_system=float(z_neuron_sys[nova]))
    print("variant effect:", {k: v for k, v in res["variant_effect_cryptic_donor_neurons"].items() if "per_seed" not in k}, flush=True)

    # ---- knockout statistics
    rows = []
    for key in ("canonical_ref", "cryptic_alt"):
        i0 = int(np.nonzero((meta.site == key) & (meta.label == "reference"))[0][0])
        for r in meta[(meta.site == key) & (meta.label == "knockout")].rbp:
            ik = int(np.nonzero((meta.site == key) & (meta.label == "knockout") & (meta.rbp == r))[0][0])
            ic_all = {"random": np.nonzero((meta.site == key) & meta.label.str.startswith("control") & (meta.rbp == r))[0],
                      "nearby": np.nonzero((meta.site == key) & meta.label.str.startswith("nearby") & (meta.rbp == r))[0]}
            gi = names.index("NOVA1") if r == "NOVA (YCAY)" else names.index(r)
            for cname, ic in ic_all.items():
                for nm, G in (("neuron", GN), ("all", GA)):
                    dk = G[:, ik] - G[:, i0]; dc = G[:, ic] - G[:, i0][:, None]            # [20, 356], [20, 20, 356]
                    z_seed = (dk - dc.mean(1)) / (dc.std(1) + 1e-12)
                    ek, ec = dk.mean(0), dc.mean(0)                                            # ensemble over seeds
                    z_ens = (ek - ec.mean(0)) / (ec.std(0) + 1e-12)
                    dD = (DN[:, ik] - DN[:, i0]).mean(); dDc = (DN[:, ic] - DN[:, i0][:, None]).mean(0)
                    rows.append(dict(site=key, control=cname, rbp=r, gradient_of=names[gi], average_over=nm, n_mutated=int(meta.n_mutated[ik]),
                                     ref_gradient_ensemble=float(G[:, i0, gi].mean()), knockout_change_ensemble=float(ek[gi]),
                                     control_change_mean=float(ec[:, gi].mean()), control_change_sd=float(ec[:, gi].std()),
                                     z_ensemble=float(z_ens[gi]), z_seeds_median=float(np.median(z_seed[:, gi])),
                                     seeds_z_gt2=int((z_seed[:, gi] > 2).sum()), seeds_z_lt_minus2=int((z_seed[:, gi] < -2).sum()),
                                     own_rank_abs_z_among_356=int((np.abs(z_ens) > abs(z_ens[gi])).sum() + 1),
                                     dev_neuron_change=float(dD), dev_neuron_change_z=float((dD - dDc.mean()) / (dDc.std() + 1e-12))))
    ko = pd.DataFrame(rows); ko.to_csv(OUT / "map2_knockout.tsv", sep="\t", index=False)
    res["knockout"] = {}
    cols = ["rbp", "n_mutated", "z_ensemble", "seeds_z_gt2", "seeds_z_lt_minus2", "own_rank_abs_z_among_356", "dev_neuron_change_z"]
    for cname in ("random", "nearby"):
        kn = ko[(ko.average_over == "neuron") & (ko.control == cname)]
        for key in ("canonical_ref", "cryptic_alt"):
            kk = kn[kn.site == key]
            grounded = kk[(kk.z_ensemble.abs() > 2) & ((kk.seeds_z_gt2 >= 15) | (kk.seeds_z_lt_minus2 >= 15)) & (kk.own_rank_abs_z_among_356 <= 18)]
            r_ = dict(n_rbps_tested=int(len(kk)), n_abs_z_ensemble_gt2=int((kk.z_ensemble.abs() > 2).sum()),
                      expected_under_gaussian_null=float(len(kk) * 2 * norm.sf(2)),
                      n_own_gradient_top5pct_most_affected=int((kk.own_rank_abs_z_among_356 <= 18).sum()),
                      n_seed_consistent=int(((kk.seeds_z_gt2 >= 15) | (kk.seeds_z_lt_minus2 >= 15)).sum()),
                      grounded_at_map2=grounded[cols].to_dict("records"),
                      nova=kk[kk.rbp.isin(["NOVA1", "NOVA2", "NOVA (YCAY)"])].to_dict("records"),
                      strongest=kk.reindex(kk.z_ensemble.abs().sort_values(ascending=False).index).head(10)[cols].to_dict("records"))
            res["knockout"][f"{key} ({cname} controls)"] = r_
            print(f"\nknockout at {key}, {cname} controls:", {k: v for k, v in r_.items() if k not in ("nova", "strongest", "grounded_at_map2")},
                  "grounded:", [x["rbp"] for x in r_["grounded_at_map2"]])
            print(kk[kk.rbp.isin(["NOVA1", "NOVA2", "NOVA (YCAY)"])][["rbp", "gradient_of", "n_mutated", "ref_gradient_ensemble", "knockout_change_ensemble", "control_change_mean",
                                                                     "control_change_sd", "z_ensemble", "seeds_z_gt2", "seeds_z_lt_minus2", "own_rank_abs_z_among_356",
                                                                     "dev_neuron_change_z"]].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
            print(pd.DataFrame(r_["strongest"]).to_string(index=False, float_format=lambda x: f"{x:.3g}"), flush=True)

    # ---- genome-wide context of the NOVA1 gradient at the canonical donor (normalized ensemble gradient, fold-0 donors)
    mz = np.load(OUT / "model_level.npz", allow_pickle=True)
    pos = np.nonzero(mz["idx"] == row)[0]
    if len(pos):
        ens = mz["ens"]; don = sites.type.values[mz["idx"]] == "donor"; v = ens[pos[0], nova]
        res["genome_context"] = dict(nova1_normalized_gradient_all_cts=float(v), percentile_among_fold0_alt_donors=pct(ens[don, nova], v),
                                     nova1_half_ensemble_same_sign=bool(np.sign(mz["half1"][pos[0], nova]) == np.sign(mz["half2"][pos[0], nova])))
    else:
        res["genome_context"] = "canonical donor not in the fold-0 alternative set"
    print("genome context:", res["genome_context"])
    save_json(res, OUT / "map2.json")


if __name__ == "__main__":
    main()
