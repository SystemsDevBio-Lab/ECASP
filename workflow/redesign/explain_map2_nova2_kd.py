#!/usr/bin/env python3
"""MAP2 and NOVA2 with knockdown-anchored models (round2_rl_train.py --anchors 0.02 --anchor-mode corr, fold 0, 20
seeds; chr2 was excluded from both the embryo data and the knockdown anchors in training).

1. In-silico NOVA2 knockdown in neural progenitor training cell types (the GSE138766 knockdown size), predicted change
   of logit usage at every MAP2 site with a NOVA2 anchor, against the measured change in human neural stem cells:
   Pearson correlation and sign agreement over the significant-cluster sites, ensemble of seeds and per seed.
2. NOVA2 knockdown on all fold-0 held-out chromosomes: Spearman of predicted and measured changes (significant and all
   anchors), and the percentile of NOVA2 among in-silico knockdowns of all 356 RBPs of the same size.
3. Same for the unanchored models (tag _sysgtex, 20 seeds) as the reference.
Usage: python explain_map2_nova2_kd.py --gpu 0
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS, R2  # noqa: E402

OUT = R2 / "explain/map2_rl"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tags", nargs="+", default=["anchored=_sysgtex_kdc0.02", "unanchored=_sysgtex"]); ap.add_argument("--out", default="map2_nova2_kd.json")
    args = ap.parse_args(); dev = f"cuda:{args.gpu}"
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    train_ct = ~ct.held_out.values
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    F = np.load(R2 / "embed/site_features.npy").reshape(len(sites), -1).astype(np.float32)
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6; F = ((F - mu) / sd).astype(np.float32)
    Z = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)["z"][:n].astype(np.float32)
    az = np.load(R2 / "kd_anchors/anchors.npz"); kx = pd.read_csv(R2 / "kd_anchors/experiments.tsv", sep="\t")
    k2 = int(np.nonzero(kx.rbp.values == "NOVA2")[0][0]); r2 = int(kx.rbp_index[k2]); dz = float(kx.delta_z[k2])
    cells = np.array([int(c) for c in str(kx.cells[k2]).split(",")]); cells = cells[train_ct[cells]]
    m = az["exp"] == k2; a_site, a_obs, a_sig, a_w = az["site"][m], az["dlogit"][m], az["significant"][m], az["weight"][m]
    is_map2 = sites.gene.values[a_site] == "ENSG00000078018"
    held = np.isin(sites.chrom.values[a_site], FOLDS[0]) & (sites.split.values[a_site] == "train")
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    res = {}
    for label, tag in (t.split("=", 1) for t in args.tags):
        P_map2, P_held, pct = [], [], []
        for seed in range(1, 21):
            path = R2 / f"runs/rlbinom_fold0_seed{seed}{tag}.pt"
            if not path.exists():
                continue
            mdl = Deviation("film", 384, 356, n, 15, np.zeros(n, int)).to(dev); mdl.load_state_dict(torch.load(path, map_location=dev)); mdl.eval()
            with torch.no_grad():
                def g(X):
                    ga, be = mdl.cond(X).chunk(2, -1); w = mdl.w.weight[0]
                    return torch.cat([ga * w, (be * w).sum(-1, keepdim=True)], -1)
                Xb = T(Z[cells])
                dgs = []
                for r in range(356):
                    Xk = Xb.clone(); Xk[:, r] += dz; dgs.append((g(Xk) - g(Xb)).mean(0))
                dG = torch.stack(dgs)  # [rbp, 33]
                idx = np.nonzero(is_map2 | held)[0]
                h = mdl.site(T(F[a_site[idx]])); H = torch.cat([h, torch.ones_like(h[:, :1])], 1)
                Pall = (H @ dG.T).cpu().numpy()  # [anchors, rbp]
            full = np.full((len(a_site), 356), np.nan); full[idx] = Pall
            P_map2.append(full[is_map2, r2]); P_held.append(full[held, r2])
            hs = held & a_sig
            rs = np.array([spearmanr(a_obs[hs], full[hs, j])[0] for j in range(356)])
            pct.append(float(np.nanmean(rs <= rs[r2])))
        if not P_map2:
            continue
        Pm = np.mean(P_map2, 0); Ph = np.mean(P_held, 0)
        sigm = a_sig[is_map2]; obs_m = a_obs[is_map2]
        map2_sites = sites.iloc[a_site[is_map2]]
        rows = [dict(site=f"{t} {p}", observed=float(o), predicted=float(q), significant_cluster=bool(s_))
                for t, p, o, q, s_ in zip(map2_sites.type, map2_sites.pos, obs_m, Pm, sigm)]
        per_seed_r = [float(pearsonr(obs_m[sigm], p[sigm])[0]) for p in P_map2]
        hs = held & a_sig
        res[label] = dict(seeds=len(P_map2),
                          map2_significant_sites=int(sigm.sum()),
                          map2_pearson_ensemble=float(pearsonr(obs_m[sigm], Pm[sigm])[0]),
                          map2_sign_agreement_ensemble=float(np.mean(np.sign(obs_m[sigm]) == np.sign(Pm[sigm]))),
                          map2_pearson_per_seed=per_seed_r, map2_seeds_positive=int(sum(r > 0 for r in per_seed_r)),
                          map2_long_exon_donor={"observed": float(obs_m[map2_sites.pos.values == 209696350][0]),
                                                "predicted": float(Pm[map2_sites.pos.values == 209696350][0]),
                                                "seeds_negative": int(sum(p[map2_sites.pos.values == 209696350][0] < 0 for p in P_map2))},
                          held_out_chromosomes_significant=int(hs.sum()), held_out_spearman_significant=float(spearmanr(a_obs[hs], Ph[a_sig[held]])[0]),
                          held_out_spearman_all_weighted_anchors=float(spearmanr(a_obs[held], Ph)[0]),
                          nova2_percentile_among_356_rbps_per_seed=pct, nova2_percentile_mean=float(np.mean(pct)),
                          map2_sites=rows)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / args.out).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print("==", k, {a: b for a, b in v.items() if a not in ("map2_sites", "map2_pearson_per_seed", "nova2_percentile_among_356_rbps_per_seed")})
        for r in v["map2_sites"]:
            if r["significant_cluster"]:
                print(f"     {r['site']:20s} observed {r['observed']:+.3f} predicted {r['predicted']:+.4f}")


if __name__ == "__main__":
    main()
