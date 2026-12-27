#!/usr/bin/env python3
"""Variant scoring with system-scale models (sys_train.py), for SNVs and indels (variant_align.py).

Usage level of a position (logit scale), before and after the variant:
  annotated site with an observed pooled usage (>= MIN_LEVEL_READS informative reads over the training systems):
      a_ref = observed logit (clipped 0.005-0.995); a_alt = a_ref + f(logit p_alt) - f(logit p_ref)
  any other position (cryptic site):
      a_ref = f(logit p_ref); a_alt = f(logit p_alt)
  p = stage-1 probability of the site's own class at the position; f = monotone calibration from logit p to the logit
  of pooled usage, fitted on the model's fit chromosomes (median per quantile bin of logit p, made non-decreasing,
  linear interpolation, constant beyond the end bins). This replaces the average-part network of the cell-type
  scoring, which was fitted on annotated sites only and put cryptic sites far too high (plan doc, evidence 29).
Per system c: usage u_c = sigmoid(a + D_c - mean over training systems of D), D from the model's site network on
the trunk features of the event-centred window (reference or alternative sequence). A deleted site has u_alt = 0.
Change in usage dU_c = u_alt,c - u_ref,c; signed so that positive = more disruption (gain: dU, loss: -dU).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sys_train import Model, R2, condition_file, EPS, SYS  # noqa: E402
from round2_train import FOLDS  # noqa: E402

MIN_LEVEL_READS = 30
LCLIP = 0.005


def logit(p, c=1e-4):
    p = np.clip(p, c, 1 - c); return np.log(p / (1 - p))


class Calibration:
    """f: logit stage-1 probability -> logit pooled usage, fitted on the fit chromosomes of a fold."""

    def __init__(self, fold, nbins=40, min_reads=50):
        import pandas as pd
        sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
        p1 = np.load(R2 / "embed/site_prob.npy").astype(float)
        z = np.load(R2 / "usage_reads/counts.npz")
        R, N = z["site_reads"][145:160].sum(0).astype(float), z["span_reads"][145:160].sum(0).astype(float)
        fit = (sites.split.values == "train") & (~np.isin(sites.chrom.values, FOLDS[fold]) if fold >= 0 else True) & (N >= min_reads)
        x = logit(p1[fit]); y = logit(R[fit] / N[fit], LCLIP)
        q = np.quantile(x, np.linspace(0, 1, nbins + 1)); b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, nbins - 1)
        self.x = np.array([np.median(x[b == k]) for k in range(nbins)])
        self.y = np.maximum.accumulate(np.array([np.median(y[b == k]) for k in range(nbins)]))

    def __call__(self, p):
        return np.interp(logit(np.asarray(p, float)), self.x, self.y)


class SysModel:
    def __init__(self, path, dev, *, bundled=False):
        d = torch.load(path, map_location="cpu", weights_only=bundled)
        if bundled:
            if d["systems"] != SYS:
                raise ValueError("Bundled expression rows do not match the expected system order")
            for k in ("mu", "sd", "mu_c", "sd_c", "proj", "train_systems"):
                d[k] = d[k].numpy()
            lc = d["log_cpm"].numpy()
        else:
            e = np.load(condition_file(d["config"]), allow_pickle=True)
            lc = e["log_cpm"][145:160].astype(np.float32)
        c = d["config"]; self.config = c; self.dev = dev
        self.mu, self.sd = d["mu"], d["sd"]; self.trs = d["train_systems"]
        Z = ((lc - d["mu_c"]) / d["sd_c"]).astype(np.float32)
        if d.get("proj") is not None:  # sys_train.py --cond-pcs
            Z = Z @ d["proj"]
        self.Z = torch.as_tensor(Z.astype(np.float32), device=dev)
        d_site = len(self.mu)
        self.m = Model(c["design"], d_site, lc.shape[1], c["rank"], c["hidden"], c["dropout"], c["cond"]).to(dev)
        self.m.load_state_dict(d["state"]); self.m.eval()

    @torch.no_grad()
    def deviation(self, F_raw):
        """Centred deviations [n, 15] (mean over training systems = 0) from raw site inputs [n, d]."""
        f = torch.as_tensor(((F_raw - self.mu) / self.sd).astype(np.float32), device=self.dev)
        D = torch.cat([self.m(f[s:s + 8192], self.Z) for s in range(0, len(f), 8192)]).cpu().numpy().astype(np.float64)
        return D - D[:, self.trs].mean(1, keepdims=True)


def usage(a, Dc):
    return 1 / (1 + np.exp(-(np.asarray(a)[:, None] + Dc)))


class SiteLevels:
    """Observed pooled usage (logit, clipped) of annotated sites with enough informative reads, by position."""

    def __init__(self, train_systems=None):
        import pandas as pd
        sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
        z = np.load(R2 / "usage_reads/counts.npz")
        trs = np.ones(15, bool) if train_systems is None else train_systems
        R, N = z["site_reads"][145:160][trs].sum(0).astype(float), z["span_reads"][145:160][trs].sum(0).astype(float)
        self.index = {(c, s, t, int(p)): i for i, (c, s, t, p) in enumerate(zip(sites.chrom, sites.strand, sites.type, sites.pos))}
        self.level = np.where(N >= MIN_LEVEL_READS, logit(R / np.maximum(N, 1), LCLIP), np.nan)
        self.R_sys, self.N_sys = z["site_reads"][145:160].T, z["span_reads"][145:160].T

    def get(self, chrom, strand, typ, pos):
        i = self.index.get((chrom, strand, typ, int(pos)), -1)
        return i, (self.level[i] if i >= 0 else np.nan)


@torch.no_grad()
def trunk_features(trunk, wins, bs=32):
    out = []
    for s in range(0, len(wins), bs):
        out.append(trunk(torch.as_tensor(np.stack(wins[s:s + bs]), device=trunk.onehot.device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def score_events(g, trunk, variants, strands, models, calib, levels, thr=0.1, dist=50):
    """Events (gain or loss with stage-1 delta >= thr) of each variant and their predicted usage per system.

    models: list of SysModel (seed ensemble; usage changes are averaged over models). Returns (events list of dicts,
    U_ref [E, 15], U_alt [E, 15], dU [E, 15] signed so that positive = more disruption, seq deltas dict)."""
    from variant_align import stage1_profiles, delta_scores, ref_window, alt_window, EVENTS
    pos = np.array([v.pos for v in variants])
    Pr, Pa, A = stage1_profiles(trunk, g, variants, strands, trunk.onehot.device, dist)
    ds = delta_scores(Pr, Pa, A, pos, dist)
    ev = []
    for i, v in enumerate(variants):
        for k in EVENTS:
            if ds[f"seq_DS_{k}"][i] >= thr:
                typ = "acceptor" if k[0] == "A" else "donor"; p_ref = int(ds[f"seq_DP_{k}"][i]); p_alt = int(ds[f"seq_DPalt_{k}"][i])
                si, lev = levels.get(v.chrom, strands[i], typ, p_ref)
                pr, pa = float(ds[f"seq_pref_{k}"][i]), float(ds[f"seq_palt_{k}"][i])
                a_ref = lev if np.isfinite(lev) else float(calib(pr))
                a_alt = (a_ref + float(calib(pa) - calib(pr))) if np.isfinite(lev) else float(calib(pa))
                ev.append(dict(variant=i, event=k, site_type=typ, direction="gain" if k[1] == "G" else "loss", pos_ref=p_ref, pos_alt=p_alt,
                               deleted=p_alt < 0, seq_delta=float(ds[f"seq_DS_{k}"][i]), p_ref=pr, p_alt=pa, site_index=si,
                               level_observed=bool(np.isfinite(lev)), a_ref=a_ref, a_alt=a_alt))
    if not ev:
        return ev, np.zeros((0, 15)), np.zeros((0, 15)), np.zeros((0, 15)), ds
    wr = [ref_window(g, variants[e["variant"]].chrom, e["pos_ref"], strands[e["variant"]]) for e in ev]
    alt_rows = [j for j, e in enumerate(ev) if not e["deleted"]]
    wa = [alt_window(g, variants[ev[j]["variant"]], ev[j]["pos_alt"], strands[ev[j]["variant"]]) for j in alt_rows]
    Fr, Fa = trunk_features(trunk, wr), trunk_features(trunk, wa)
    a_ref = np.array([e["a_ref"] for e in ev]); a_alt = np.array([e["a_alt"] for e in ev])
    sign = np.array([1.0 if e["direction"] == "gain" else -1.0 for e in ev])[:, None]
    Ur, Ua = np.zeros((len(ev), 15)), np.zeros((len(ev), 15))
    for m in models:
        ur = usage(a_ref, m.deviation(Fr)); ua = np.zeros_like(ur)
        if alt_rows:
            ua[alt_rows] = usage(a_alt[alt_rows], m.deviation(Fa))
        Ur += ur / len(models); Ua += ua / len(models)
    return ev, Ur, Ua, sign * (Ua - Ur), ds
