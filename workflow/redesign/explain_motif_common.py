#!/usr/bin/env python3
"""Shared pieces for the motif-grounding tests (explain_motif_data.py, explain_motif_model.py, explain_motif_map2.py).

Question: when a site's deviation (data) or the model's gradient (model) moves with an RBP's expression across cell
types, is that direction tied to the RBP's own binding motifs near the site, in the positions the RNA map predicts?

Regions (window index 400 = the site; transcript orientation; motif hits counted at their start position)
  0: -400..-101   1: -100..-21   2: -20..+20   3: +21..+100   4: +101..+400
  donor (pos = last exon base):     0 upstream, mostly exon/upstream intron   1 exon   2 site   3 downstream intron   4 downstream intron
  acceptor (pos = first exon base): 0 upstream intron   1 upstream intron (branch point)   2 site (polypyrimidine tract + exon start)   3 exon   4 downstream, mostly exon/intron
Usage at a site = reads using it / reads whose transcript spans it, so for a cassette exon both of its sites track
inclusion. RNA map (inclusion = positive correlation / gradient): binding in the downstream intron (donor regions 3, 4)
promotes inclusion; binding in the upstream intron (acceptor regions 0, 1) promotes skipping; NOVA and PTBP1 binding in
the exon promotes skipping; PTBP1 on the polypyrimidine tract (acceptor region 2) promotes skipping.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, logit_u, EPS, FOLDS, R2, MIN_EVAL  # noqa: E402

OUT = R2 / "explain/motif"
REGIONS = [(0, 300), (300, 380), (380, 421), (421, 501), (501, 801)]
REGION_NAMES = ["-400..-101", "-100..-21", "-20..+20", "+21..+100", "+101..+400"]
REGION_ROLE = {"donor": ["upstream (exon / upstream intron)", "exon", "site", "downstream intron", "downstream intron (distal)"],
               "acceptor": ["upstream intron (distal)", "upstream intron", "site (polypyrimidine tract)", "exon", "downstream (exon / downstream intron)"]}
TYPES = ["donor", "acceptor"]
COMBOS = [(t, k) for t in TYPES for k in range(5)]
N_PC = 10  # top principal components of the other RBPs' expression removed in the collinearity control

# paralogs that share binding preferences (treated as one family when ranking the diagonal)
PARALOGS = [["RBFOX1", "RBFOX2", "RBFOX3"], ["NOVA1", "NOVA2"], ["PTBP1", "PTBP2", "PTBP3"], ["ELAVL1", "ELAVL2", "ELAVL3", "ELAVL4"],
            ["CELF1", "CELF2", "CELF3", "CELF4"], ["MBNL1", "MBNL2"], ["ESRP1", "ESRP2"], ["HNRNPH1", "HNRNPH2", "HNRNPH3", "HNRNPF"],
            ["KHDRBS1", "KHDRBS2", "KHDRBS3"], ["PCBP1", "PCBP2", "PCBP3", "HNRNPK"], ["IGF2BP1", "IGF2BP2", "IGF2BP3"],
            ["TRA2A", "TRA2B"], ["PUM1", "PUM2"], ["TIA1", "TIAL1"], ["HNRNPA1", "HNRNPA2B1", "HNRNPA3", "HNRNPA0"], ["HNRNPD", "HNRNPDL"],
            ["RBM4", "RBM4B"], ["RBM15", "RBM15B"], ["CSTF2", "CSTF2T"], ["YBX1", "YBX3"], ["FUBP1", "FUBP3", "KHSRP"],
            ["HNRNPR", "SYNCRIP"], ["RBM5", "RBM6", "RBM10"], ["HNRNPL", "HNRNPLL"], ["CPEB1", "CPEB4"], ["SRSF10", "SRSF12"],
            ["FUS", "TAF15", "EWSR1"], ["NONO", "SFPQ"]]

# canonical motifs for the RNA-map check (IUPAC, DNA alphabet in transcript orientation); expected sign of the
# correlation / gradient between the RBP's expression and site usage, per (site type, region)
DOWN_INC_UP_SKIP = {("donor", 3): 1, ("donor", 4): 1, ("acceptor", 0): -1, ("acceptor", 1): -1}
CANONICAL = {
    "NOVA (YCAY)": dict(pattern="YCAY", rbps=["NOVA1", "NOVA2"], expect={**DOWN_INC_UP_SKIP, ("donor", 1): -1, ("acceptor", 3): -1}),
    "RBFOX (UGCAUG)": dict(pattern="TGCATG", rbps=["RBFOX1", "RBFOX2", "RBFOX3"], expect=dict(DOWN_INC_UP_SKIP)),
    "PTBP (CU-rich, YUCUY)": dict(pattern="YTCTY", rbps=["PTBP1", "PTBP2"], expect={("acceptor", 0): -1, ("acceptor", 1): -1, ("acceptor", 2): -1, ("donor", 1): -1, ("acceptor", 3): -1},
                                  expect_rbps=["PTBP1"]),
    "ESRP (UGG-rich, UGGUG)": dict(pattern="TGGTG", rbps=["ESRP1", "ESRP2"], expect=dict(DOWN_INC_UP_SKIP)),
    "MBNL (YGCY)": dict(pattern="YGCY", rbps=["MBNL1", "MBNL2"], expect=dict(DOWN_INC_UP_SKIP)),
    "CELF (UGU-rich, UGUK)": dict(pattern="TGTK", rbps=["CELF1", "CELF2", "CELF4"], expect=dict(DOWN_INC_UP_SKIP), tentative=True),
    "QKI (ACUAA)": dict(pattern="ACTAA", rbps=["QKI"], expect=dict(DOWN_INC_UP_SKIP)),
}
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "Y": "CT", "R": "AG", "K": "GT", "M": "AC", "S": "CG", "W": "AT", "N": "ACGT"}


def base_data():
    sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, n_sys = load()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True)
    names = list(e["rbp_names"])
    mrbps = [l.strip() for l in open(R2 / "embed/motif_rbps.txt") if l.strip()]
    train_ct = ~ct.held_out.values
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    return dict(sites=sites, ct=ct, R=R, N=N, F=F, X_cond=X_cond, sys_idx=sys_idx, n_sys=n_sys, z=e["z"][:len(ct)].astype(np.float64),
                names=names, mrbps=mrbps, midx=np.array([names.index(r) for r in mrbps]), train_ct=train_ct, alt=alt,
                n_train_reads=(N * train_ct[None]).sum(1))


def site_sets(b):
    s = b["sites"]; tr = s.split.values == "train"; f0 = np.isin(s.chrom.values, FOLDS[0])
    cov = ((b["N"] >= MIN_EVAL) & b["train_ct"][None]).sum(1)
    return {"data": np.nonzero(tr & b["alt"] & (cov >= 10))[0],
            "fold0_covered": np.nonzero(tr & f0 & b["alt"] & (cov >= 10))[0],
            "fold0_alt": np.nonzero(tr & f0 & b["alt"] & (b["n_train_reads"] >= 30))[0]}


def observed_deviation(b, idx):
    """[n, training cell types] centred clipped-logit deviation (nan where < MIN_EVAL reads) and the coverage mask."""
    tr = np.nonzero(b["train_ct"])[0]
    R, N = b["R"][idx][:, tr], b["N"][idx][:, tr]
    W = N >= MIN_EVAL; L = logit_u(R, N)
    with np.errstate(all="ignore"):
        Y = L - np.nanmean(np.where(W, L, np.nan), 1, keepdims=True)
    return np.where(W, Y, 0.0), W


def masked_corr(Y, W, Z):
    """Per-site Pearson correlation over the covered cell types between Y[s] and every column of Z [C, Q] -> [n, Q]."""
    W = W.astype(np.float64); Y = Y * W
    n = W.sum(1, keepdims=True)
    Sy, Syy = Y.sum(1, keepdims=True), (Y ** 2).sum(1, keepdims=True)
    Sz, Szz, Syz = W @ Z, W @ Z ** 2, Y @ Z
    cov = Syz - Sy * Sz / n; vz = Szz - Sz ** 2 / n; vy = Syy - Sy ** 2 / n
    with np.errstate(all="ignore"):
        return cov / np.sqrt(np.maximum(vy, 1e-12) * np.maximum(vz, 1e-12))


def residualized_expression(z_train, cols, k=N_PC):
    """Each requested column of z (training cell types x 356 RBPs) with its projection on the top k principal
    components of the other RBPs' expression removed."""
    out = np.zeros((z_train.shape[0], len(cols)))
    zc = z_train - z_train.mean(0)
    for j, c in enumerate(cols):
        U = np.linalg.svd(np.delete(zc, c, 1), full_matrices=False)[0][:, :k]
        y = zc[:, c]; out[:, j] = y - U @ (U.T @ y)
    return out


def motif_groups(dens, types):
    """{(type, region): (high [n, P] bool, low [n, P] bool)} among sites of that type.
    High = density > 0 and >= the 90th percentile (when more than 90% have no hit, this is 'hit present').
    Low (reference) = no hit when at least a quarter of the sites have none; for motifs so frequent that fewer than a
    quarter lack a hit, the bottom quarter of densities (sites without any hit would be an atypical minority)."""
    out = {}
    for t, k in COMBOS:
        rows = types == t; d = dens[..., k]
        q90 = np.quantile(d[rows], 0.9, axis=0); q25 = np.quantile(d[rows], 0.25, axis=0)
        lo = (d <= q25[None]) & rows[:, None]
        hi = (d > 0) & (d >= q90[None]) & (d > q25[None]) & rows[:, None]
        out[(t, k)] = (hi, lo)
    return out


def shuffle_z(V, dens_shuf, types, real_t):
    """Composition control: for every (type, region), Welch t of every shuffled motif m against every column r of V;
    returns {(type, region): (z [P, P] of the real t[m, r] among the shuffles of motif m, share of shuffles with
    |t| >= |real t| and the same sign [P, P], mean shuffled t [P, P])}. dens_shuf [n, S, P, 5]; real_t {key: [P, P]}."""
    S, P = dens_shuf.shape[1], dens_shuf.shape[2]
    ts = {key: np.full((S, P, V.shape[1]), np.nan) for key in COMBOS}
    for s in range(S):
        g = motif_groups(dens_shuf[:, s].astype(np.float32), types)
        for key in COMBOS:
            hi, lo = g[key]
            ts[key][s] = shift_stats(V, hi, lo)[1]
    out = {}
    for key in COMBOS:
        T = ts[key]; rt = real_t[key]
        with np.errstate(all="ignore"):
            z = (rt - np.nanmean(T, 0)) / (np.nanstd(T, 0) + 1e-9)
            share = np.mean((np.abs(T) >= np.abs(rt)[None]) & (np.sign(T) == np.sign(rt)[None]), 0)
        out[key] = (z, share, np.nanmean(T, 0))
    return out


def criteria(t_raw, p_raw, t_res, p_res, pm, shz, fdr_raw=None, fdr_res=None):
    """The four data/model criteria on aligned 1-d arrays (one entry per RBP x type x region)."""
    fr = bh(p_raw) if fdr_raw is None else fdr_raw; fs = bh(p_res) if fdr_res is None else fdr_res
    sig_raw = fr < 0.05; sig_res = (fs < 0.05) & (np.sign(t_res) == np.sign(t_raw))
    specific = pm <= 0.05; beyond = (np.abs(shz) >= 2) & (np.sign(shz) == np.sign(t_raw))
    return sig_raw, sig_res, specific, beyond, sig_raw & sig_res & specific & beyond


def criteria_null(mats, fam, n_perm=1000, seed=0):
    """Calibrates the number of (RBP, type, region) passing all four criteria: the same pipeline applied to mismatched
    pairs (motif of RBP pi(r) against expression of RBP r, pi a random permutation, family pairs dropped).
    mats[key] = dict(t_raw, p_raw, t_res, p_res, pm, shz), each [P motifs, P expressions]."""
    P = fam.shape[0]; cols = np.arange(P)

    def count(m_of_r):
        keep = ~fam[m_of_r, cols] | (m_of_r == cols)
        arr = {f: np.concatenate([mats[k][f][m_of_r, cols][keep] for k in COMBOS]) for f in ("t_raw", "p_raw", "t_res", "p_res", "pm", "shz")}
        ok = np.isfinite(arr["t_raw"]) & np.isfinite(arr["t_res"]) & np.isfinite(arr["pm"]) & np.isfinite(arr["shz"])
        arr = {f: v[ok] for f, v in arr.items()}
        res = criteria(arr["t_raw"], arr["p_raw"], arr["t_res"], arr["p_res"], arr["pm"], arr["shz"])
        return [int(x.sum()) for x in res], int(ok.sum())
    obs, n_obs = count(cols)
    rng = np.random.default_rng(seed); null = []
    for _ in range(n_perm):
        null.append(count(rng.permutation(P))[0])
    null = np.array(null, float)
    names = ["sig_raw", "sig_res", "specific", "beyond_composition", "passes_all"]
    return {nm: dict(observed=obs[i], null_mean=float(null[:, i].mean()), null_q95=float(np.quantile(null[:, i], 0.95)),
                     p=float((1 + (null[:, i] >= obs[i]).sum()) / (1 + n_perm))) for i, nm in enumerate(names)} | {"n_tests": n_obs}


def shift_stats(V, hi, no, min_n=30):
    """V [n, Q] per-site values; hi/no [n, P] masks. Returns mean difference [P, Q], Welch t [P, Q], n_hi, n_no."""
    assert np.isfinite(V).mean() > 0.999, "too many non-finite per-site values"
    V = np.nan_to_num(V)
    A, B = hi.astype(np.float64), no.astype(np.float64)
    nA, nB = A.sum(0)[:, None], B.sum(0)[:, None]
    mA, mB = (A.T @ V) / np.maximum(nA, 1), (B.T @ V) / np.maximum(nB, 1)
    vA = (A.T @ V ** 2) / np.maximum(nA, 1) - mA ** 2; vB = (B.T @ V ** 2) / np.maximum(nB, 1) - mB ** 2
    vA *= nA / np.maximum(nA - 1, 1); vB *= nB / np.maximum(nB - 1, 1)
    d = mA - mB; t = d / np.sqrt(vA / np.maximum(nA, 1) + vB / np.maximum(nB, 1) + 1e-30)
    bad = ((nA < min_n) | (nB < min_n))[:, 0]
    d[bad] = np.nan; t[bad] = np.nan
    return d, t, nA[:, 0].astype(int), nB[:, 0].astype(int)


def family_mask(mrbps, dens):
    """[P, P] bool: same paralog family, or motif densities correlated >= 0.8 across sites (indistinguishable motifs)."""
    P = len(mrbps); fam = np.eye(P, dtype=bool)
    for grp in PARALOGS:
        ii = [mrbps.index(g) for g in grp if g in mrbps]
        for a in ii:
            for c in ii:
                fam[a, c] = True
    V = dens.transpose(1, 0, 2).reshape(P, -1)
    fam |= np.corrcoef(V) >= 0.8
    return fam


def double_centre(S):
    S = np.where(np.isfinite(S), S, np.nan)
    return S - np.nanmean(S, 1, keepdims=True) - np.nanmean(S, 0, keepdims=True) + np.nanmean(S)


def motif_percentiles(S, fam):
    """pm[m, r]: share of non-family motifs of r whose |S_dc[., r]| >= |S_dc[m, r]| (S double-centred), and
    pe[r]: the same for the diagonal within row r over non-family expressions."""
    D = np.abs(double_centre(S)); P = S.shape[0]
    pm = np.full((P, P), np.nan)
    for r in range(P):
        comp = ~fam[:, r] & np.isfinite(D[:, r])
        if comp.sum() < 10:
            continue
        ref = np.sort(D[comp, r])
        pm[:, r] = np.where(np.isfinite(D[:, r]), 1 - np.searchsorted(ref, D[:, r], side="left") / len(ref), np.nan)
    pe = np.full(P, np.nan)
    for r in range(P):
        comp = ~fam[r, :] & np.isfinite(D[r, :])
        if comp.sum() >= 10 and np.isfinite(D[r, r]):
            pe[r] = float((D[r, comp] >= D[r, r]).mean())
    return pm, pe


def diagonal_specificity(S, fam, n_perm=10000, seed=0):
    """S [P motifs, P expressions] (same RBP order), double-centred. Per RBP r: motif percentile (share of non-family
    motifs m with |S_dc[m, r]| >= |S_dc[r, r]|: does r's own motif stand out for r's expression?) and expression
    percentile (the same within row r over non-family expressions). Summary: mean motif percentile over RBPs with a
    finite diagonal (0.5 expected without grounding); permutation null: motif labels permuted among RBPs."""
    pm, pe = motif_percentiles(S, fam); P = S.shape[0]
    diag = np.diag(pm).copy(); cols = np.nonzero(np.isfinite(diag))[0]
    obs = float(np.nanmean(diag))
    rng = np.random.default_rng(seed); null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(P); m = perm[cols]
        v = pm[m, cols][~fam[m, cols]]
        null[i] = np.nanmean(v)
    return dict(motif_percentile=diag, expression_percentile=pe, mean_motif_percentile=obs,
                perm_p=float((1 + (null <= obs).sum()) / (1 + n_perm)), null_mean=float(null.mean()), null_sd=float(null.std()),
                mean_expression_percentile=float(np.nanmean(pe)), n_rbps=int(len(cols)), pm=pm)


def joint_specificity(pms, fam, n_perm=10000, seed=0):
    """Across all (type, region) combinations at once, per RBP: the best (smallest) and the mean diagonal motif
    percentile over the combinations; null: one permutation of motif labels applied to every combination."""
    PM = np.stack(pms); P = PM.shape[1]
    with np.errstate(all="ignore"):
        D = np.stack([np.diag(x) for x in pms])
        best = np.nanmin(D, 0); mean = np.nanmean(D, 0)
    cols = np.nonzero(np.isfinite(best))[0]; obs, obs_m = float(np.nanmean(best[cols])), float(np.nanmean(mean[cols]))
    rng = np.random.default_rng(seed); null = np.empty(n_perm); null_m = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(P); m = perm[cols]
        with np.errstate(all="ignore"):
            v = np.nanmin(PM[:, m, cols], 0); vm = np.nanmean(PM[:, m, cols], 0)
        bad = fam[m, cols]
        null[i] = np.nanmean(np.where(bad, np.nan, v)); null_m[i] = np.nanmean(np.where(bad, np.nan, vm))
    return dict(best_motif_percentile=best, mean_best=obs, null_mean=float(np.nanmean(null)),
                perm_p=float((1 + (null <= obs).sum()) / (1 + n_perm)),
                mean_over_combinations=obs_m, null_mean_over_combinations=float(np.nanmean(null_m)),
                perm_p_mean_over_combinations=float((1 + (null_m <= obs_m).sum()) / (1 + n_perm)))


def diag_tests(V, hi_no, fam, n_perm=10000):
    """V [n, P] per-site values against each motif RBP's expression (same order as motifs). For every (type, region):
    the full motif x expression matrix of Welch t (high-motif vs no-motif sites), its diagonal, and the specificity."""
    from scipy.stats import norm
    out = {}
    for key in COMBOS:
        hi, no = hi_no[key]
        d, t, nA, nB = shift_stats(V, hi, no)
        spec = diagonal_specificity(t, fam, n_perm)
        out[key] = dict(t=t, d=d, n_hi=nA, n_no=nB, diag_t=np.diag(t).copy(), diag_d=np.diag(d).copy(),
                        diag_p=2 * norm.sf(np.abs(np.diag(t))), spec=spec)
    out["joint"] = joint_specificity([out[k]["spec"]["pm"] for k in COMBOS], fam, n_perm)
    return out


def bh(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = np.isfinite(p)
    q = p[ok]; o = np.argsort(q); r = q[o] * len(q) / (np.arange(len(q)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; tmp = np.empty_like(q); tmp[o] = np.minimum(r, 1); out[ok] = tmp
    return out


def kmer_density(seq, pattern):
    """seq [n, 801] codes (0-3 ACGT, 4 N); pattern IUPAC. Density of match start positions per region -> [n, 5]."""
    k = len(pattern); L = seq.shape[1]
    hit = np.ones((seq.shape[0], L - k + 1), bool)
    for j, ch in enumerate(pattern):
        allowed = np.zeros(5, bool); allowed[["ACGT".index(x) for x in IUPAC[ch]]] = True
        hit &= allowed[seq[:, j:L - k + 1 + j]]
    hit = np.pad(hit, ((0, 0), (0, k - 1)))
    return np.stack([hit[:, a:c].mean(1) for a, c in REGIONS], 1)


def composition_controls(pattern, max_n=200, seed=0):
    """Distinct rearrangements of the pattern's positions (same letters / IUPAC classes), excluding the pattern."""
    perms = sorted(set("".join(p) for p in itertools.permutations(pattern)) - {pattern})
    if len(perms) > max_n:
        perms = list(np.random.default_rng(seed).choice(perms, max_n, replace=False))
    return perms


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return [conv(x) for x in o.tolist()] if o.dtype != object else o.tolist()
        if isinstance(o, float):
            return None if not np.isfinite(o) else o
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(x) for x in o]
        return o
    Path(path).write_text(json.dumps(conv(obj), indent=1))


def canonical_tests(V, seq, types, names, ctrl_cache=None):
    """RNA-map check with literature motifs. V [n, 356] per-site values against every RBP's expression (names order).
    For each canonical motif and each (type, region): Welch t (high vs no motif) for every RBP's expression; for the
    motif's own RBPs: t, the rank of their t among all 356 RBPs in the expected direction (1 = strongest), and the
    composition-matched control: the same t for rearranged k-mers with the same letters (z and share of controls at
    least as extreme in the expected direction, or in absolute value when no direction is expected).
    ctrl_cache: dict pattern -> densities, reused between calls on the same sites."""
    from scipy.stats import norm
    ctrl_cache = {} if ctrl_cache is None else ctrl_cache
    rows = []
    for mname, spec in CANONICAL.items():
        pat = spec["pattern"]; rb = [r for r in spec["rbps"] if r in names]; ri = [names.index(r) for r in rb]
        if pat not in ctrl_cache:
            ctrl = composition_controls(pat)
            ctrl_cache[pat] = (ctrl, kmer_density(seq, pat), np.stack([kmer_density(seq, c) for c in ctrl], 1))
        ctrl, dens, cdens = ctrl_cache[pat]
        g_real = motif_groups(dens[:, None, :], types); g_ctrl = motif_groups(cdens, types)
        for key in COMBOS:
            hi, no = g_real[key]
            d, t, nA, nB = shift_stats(V, hi, no)
            t = t[0]; d = d[0]
            hc, nc = g_ctrl[key]
            _, tc, _, _ = shift_stats(V[:, ri], hc, nc)  # [n_ctrl, len(ri)]
            e = spec["expect"].get(key, 0)
            for j, (r, c) in enumerate(zip(rb, ri)):
                if not np.isfinite(t[c]):
                    continue
                sgn = e if e != 0 else np.sign(t[c])
                allv = sgn * t; rank = int((allv > allv[c]).sum() + 1)
                tcj = tc[:, j]; tcj = tcj[np.isfinite(tcj)]
                ctrl_z = float((t[c] - tcj.mean()) / (tcj.std() + 1e-12)) if len(tcj) > 2 else np.nan
                ctrl_share = float((sgn * tcj >= sgn * t[c]).mean()) if len(tcj) else np.nan
                rows.append(dict(motif=mname, pattern=pat, rbp=r, type=key[0], region=REGION_NAMES[key[1]], role=REGION_ROLE[key[0]][key[1]],
                                 expected=e, expected_for_this_rbp=bool(e != 0 and r in spec.get("expect_rbps", spec["rbps"])),
                                 tentative=bool(spec.get("tentative", False)), n_high=int(nA[0]), n_low=int(nB[0]),
                                 mean_shift=float(d[c]), t=float(t[c]), p=float(2 * norm.sf(abs(t[c]))),
                                 rank_among_356_rbps=rank, n_controls=len(tcj), control_z=ctrl_z, control_share_as_extreme=ctrl_share))
    return pd.DataFrame(rows)
