#!/usr/bin/env python3
"""Round 2 of the ECASP redesign (ECASP_IMPROVEMENT_PLAN_zh.md, items 10-24): train the cell-type deviation part on
frozen round-1 site features, with five-fold cross-validation over the training chromosomes.

Data
  site features   round2/embed/site_features.npy (4 trunk segments x {site, +-50, +-300} x 32 channels)
  labels          round2/usage/counts.npz: reads using the site and reads spanning it, per cell type; each pair is
                  capped at 500 effective reads (counts scaled down proportionally)
  conditions      round2/condition/rbp_expression.npz (346 RBPs, standardized on training cell types)

Model
  deviation(s, c), constrained to sum to zero over the training cell types covered at site s, added to a fixed offset:
  the observed mean over covered training cell types of logit usage at s. Loss: binomial likelihood of the reads.
  designs  interaction: site net u(f) dotted with condition net v(x_c), plus a condition-only offset
           film:        site net h(f); deviation = w . (gamma(x_c) * h + beta(x_c))
           identity:    like interaction, but the condition is a learned embedding of the cell type plus one of its
                        system (no expression); for held-out cell types only the system embedding is available, which
                        makes it the "system identity" comparison of item 23
  condition input for the expression designs: [system RBP vector, cell-type RBP vector minus system RBP vector]
  average part: a separate site net regressing the observed mean logit usage (reported, not used by the main metric)

Main metric (item 21): Pearson correlation between predicted and observed deviations over (site, cell type) pairs
with >= 150 spanning reads, at held-out sites; observed deviation = logit usage minus its mean over the covered
training cell types at that site. Reported for training cell types and for held-out cell types.

Per-cell-type global offset (--ct-offset, default none = unchanged behaviour). The offset of cell type c is fitted on
the fit chromosomes' alternative sites as a two-way additive model of the logit usage, L(s, c) = a(s) + o(c), with
a(s) the plain mean over covered training cell types (like the fixed site offset) and o(c) the mean weighted by
N / (N + 50) (like the loss); o is centred over the training cell types, and held-out cell types get their own value
from their labels on the same sites (conditional). Saved as runs/<name>_ctoff.npy (145 values).
  remove  the deviation target loses o(c) (re-centred at each site over the covered training cell types); epochs are
          chosen and an extra result block (offset_removed_target) reported on the target without o(c)
  term    film design only: D(s, c) = FiLM(h_s, x_c) + a_s t_c, with a_s = [h_s, 1] . u (a site amplitude read from the
          site net, u initialized to (0, ..., 0, 1)) and t_c a free per-cell-type parameter initialized at o(c); t does
          not depend on RBP expression, so gradient attributions over the condition only see the FiLM part
--ct-offset-amp usage (with remove or term): the offset enters as amp(s) o(c), amp a step function of the site's pooled
usage over training cell types (bins USAGE_BINS; per bin, the read-weighted slope of the site-centred logit usage on
the site-centred o(c) over the fit sites, alternated with the amplitude-weighted fit of o and scaled to mean 1 over the
alternative fit sites; the pooled usage of every site is known, as is the fixed site offset). remove subtracts
amp(s) o(c); term uses amp(s) ([h_s, 1] . u) t_c (amp passed as an extra, unstandardized last input column).
Saved as runs/<name>_ctamp.npy (one value per site). --amp-pooled-file replaces the observed pooled usage that places
sites in the bins by a given per-site value (e.g. predicted from the site features), so that the evaluation sites' own
labels do not enter the prediction. --site-usage-input observed gives any design the observed pooled usage as an extra
site input (the information the usage-dependent offset uses), for a like-for-like comparison.

Usage: python round2_train.py --design interaction --fold 0 --gpu 0      (fold -1: all training chromosomes)
"""
import argparse
import warnings
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", category=RuntimeWarning)
BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
R2 = BASE / "round2"
CAP, MIN_EVAL, MIN_MEAN = 500.0, 150, 30
FOLDS = {0: ["chr2", "chr13", "chr20"], 1: ["chr4", "chr12", "chr21", "chrY"], 2: ["chr8", "chr14", "chr17"],
         3: ["chr10", "chr15", "chr19"], 4: ["chr16", "chr18", "chr22", "chrX"]}


EPS = 0.02


def logit_u(R, N):
    """Observed logit usage, clipped to [EPS, 1 - EPS]. Clipping (rather than adding pseudo-counts) keeps constitutive
    sites at the same value whatever the read depth, so depth differences between cell types do not show up as
    deviations."""
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load(condition="rbp_expression.npz", labels="usage"):
    """labels: "usage" (transcript-based, round2_usage.py) or "usage_reads" (junction reads, round2_usage_reads.py)"""
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t")
    z = np.load(R2 / labels / "counts.npz", allow_pickle=True)
    ct = pd.read_csv(R2 / "cell_types.tsv", sep="\t"); n = len(ct)
    R, N = z["site_reads"][:n].T.astype(np.float32), z["span_reads"][:n].T.astype(np.float32)  # [sites, cell types]
    scale = np.minimum(1.0, CAP / np.maximum(N, 1)); Rc, Nc = R * scale, N * scale
    F = np.load(R2 / "embed/site_features.npy").reshape(len(sites), -1).astype(np.float32)
    e = np.load(R2 / "condition" / condition, allow_pickle=True)
    conds = list(e["conditions"]); z_rbp = e["z"]
    sys_of = ct.system.values
    x_ct = z_rbp[:n]; x_sys = np.stack([z_rbp[conds.index(f"system:{s}")] for s in sys_of])
    X_cond = np.concatenate([x_sys, x_ct - x_sys], 1).astype(np.float32)
    systems = sorted(set(sys_of)); sys_idx = np.array([systems.index(s) for s in sys_of])
    return sites, ct, R, N, Rc, Nc, F, X_cond, sys_idx, len(systems)


class SeqEncoder(nn.Module):
    """Trainable encoder of the +-400 nt window around the site (codes 0-3, 4 = N): convolutions learn short sequence
    patterns such as RBP binding motifs; mean and max over five regions relative to the site keep where they occur."""
    REGIONS = [(0, 300), (300, 380), (380, 421), (421, 501), (501, 801)]

    def __init__(self, ch=64, out=128, p=0.2):
        super().__init__()
        self.onehot = nn.Embedding(5, 4); self.onehot.weight.data = torch.cat([torch.eye(4), torch.zeros(1, 4)]); self.onehot.weight.requires_grad = False
        self.conv0 = nn.Conv1d(4, ch, 9, padding=4)
        self.blocks = nn.ModuleList([nn.Conv1d(ch, ch, 9, padding=4 * d, dilation=d) for d in (2, 4, 8)])
        self.proj = nn.Sequential(nn.Linear(ch * len(self.REGIONS) * 2, out), nn.ReLU(), nn.Dropout(p))

    def forward(self, codes):
        x = self.onehot(codes).transpose(1, 2)
        x = torch.relu(self.conv0(x))
        for b in self.blocks:
            x = x + torch.relu(b(x))
        pooled = [torch.cat([x[:, :, a:c].mean(-1), x[:, :, a:c].amax(-1)], 1) for a, c in self.REGIONS]
        return self.proj(torch.cat(pooled, 1))


class SiteNet(nn.Module):
    def __init__(self, d_in, d_out, hidden=256, p=0.2, seq_len=0):
        super().__init__()
        self.seq_len = seq_len
        self.seq = SeqEncoder() if seq_len else None
        d = d_in - seq_len + (128 if seq_len else 0)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_out))

    def forward(self, f):
        if self.seq_len:
            f = torch.cat([f[:, :-self.seq_len], self.seq(f[:, -self.seq_len:].long())], 1)
        return self.net(f)


class MotifDeviation(nn.Module):
    """Motif-grounded deviation: delta(s, c) = offset(c) + sum_k z_k(c) * g_k(s), where z_k(c) is the standardized
    expression of RBP k in cell type c and g_k(s) depends only on RBP k's motif density in five regions around the site,
    a learned embedding of RBP k, and the site's sequence representation. Each RBP's contribution z_k(c) g_k(s) is
    exact (no gradients needed). motif_perm: the same model with motif profiles reassigned among RBPs."""

    def __init__(self, d_site, d_cond, Z, n_regions=5, rank=32, hidden=256, dropout=0.2):
        super().__init__()
        K = Z.shape[1]; self.K, self.R = K, n_regions
        self.site = SiteNet(d_site, rank, hidden, dropout)
        self.rbp_emb = nn.Embedding(K, 16)
        self.g = nn.Sequential(nn.Linear(n_regions + 16 + rank, 64), nn.ReLU(), nn.Linear(64, 1))
        self.cond = nn.Sequential(nn.Linear(d_cond, 64), nn.ReLU(), nn.Linear(64, 1))
        self.register_buffer("Z", torch.as_tensor(Z, dtype=torch.float32))
        self.motif_scale = 10.0  # hit densities are ~0.01-0.1

    def contributions(self, f):
        d_site = f.shape[1] - self.K * self.R
        h = self.site(f[:, :d_site])  # [B, rank]
        m = f[:, d_site:].reshape(-1, self.K, self.R) * self.motif_scale
        B = f.shape[0]
        e = self.rbp_emb.weight[None].expand(B, -1, -1)
        g = self.g(torch.cat([m, e, h[:, None, :].expand(-1, self.K, -1)], -1))[..., 0]  # [B, K]
        return g

    def forward(self, f, X_cond, held=None):
        g = self.contributions(f)
        return g @ self.Z.T + self.cond(X_cond)[:, 0][None, :]


class Deviation(nn.Module):
    def __init__(self, design, d_site, d_cond, n_ct, n_sys, sys_idx, rank=32, hidden=256, dropout=0.2, seq_len=0):
        super().__init__()
        self.design = design
        self.site = SiteNet(d_site, rank, hidden, dropout, seq_len)
        if design == "offset":  # baseline: one shift per cell type (from its expression), the same at every site
            self.cond = nn.Sequential(nn.Linear(d_cond, 64), nn.ReLU(), nn.Linear(64, 1))
        elif design in ("identity", "system"):
            self.ct_emb = nn.Embedding(n_ct, rank); self.sys_emb = nn.Embedding(n_sys, rank)
            self.ct_off = nn.Embedding(n_ct, 1); self.sys_off = nn.Embedding(n_sys, 1)
            for m in (self.ct_emb, self.sys_emb, self.ct_off, self.sys_off):
                nn.init.normal_(m.weight, std=0.01)
            self.register_buffer("sys_idx", torch.as_tensor(sys_idx))
        else:
            self.cond = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_cond, 128), nn.ReLU(), nn.Linear(128, 2 * rank if design == "film" else rank + 1))
            if design == "film":
                self.w = nn.Linear(rank, 1, bias=False)

    def cond_vectors(self, X_cond, held=None):
        if self.design == "system":  # system identity only: same vector for every cell type of a system
            return self.sys_emb(self.sys_idx), self.sys_off(self.sys_idx)
        if self.design == "identity":
            ids = torch.arange(self.ct_emb.num_embeddings, device=self.sys_idx.device)
            v = self.sys_emb(self.sys_idx) + self.ct_emb(ids)
            b = self.sys_off(self.sys_idx) + self.ct_off(ids)
            if held is not None:  # held-out cell types: system part only
                v = torch.where(held[:, None], self.sys_emb(self.sys_idx), v)
                b = torch.where(held[:, None], self.sys_off(self.sys_idx), b)
            return v, b
        return self.cond(X_cond), None

    def forward(self, f, X_cond, held=None):
        if self.design == "offset":
            return self.cond(X_cond)[:, 0][None, :].expand(f.shape[0], -1)
        h = self.site(f)  # [B, rank]
        v, b = self.cond_vectors(X_cond, held)
        if self.design in ("identity", "system"):
            return h @ v.T + b.T
        if self.design == "interaction":
            return h @ v[:, :-1].T + v[:, -1][None, :]
        gamma, beta = v.chunk(2, -1)  # film
        return (h[:, None, :] * gamma[None] + beta[None]) @ self.w.weight[0]


class FilmCtOffset(Deviation):
    """FiLM deviation plus a per-cell-type offset outside the RBP pathway (--ct-offset term):
    D(s, c) = FiLM(h_s, x_c) + a_s t_c, a_s = [h_s, 1] . u, t_c a free parameter (initialized at t_init).
    The FiLM modules are built first with the same random draws as Deviation("film"), so a run starts from the same
    FiLM weights as the plain film run of the same seed."""

    def __init__(self, d_site, d_cond, n_ct, n_sys, sys_idx, t_init, rank=32, hidden=256, dropout=0.2, seq_len=0, amp_col=False):
        # amp_col: the last input column is a fixed site amplitude that multiplies a_s (--ct-offset-amp usage)
        super().__init__("film", d_site - int(amp_col), d_cond, n_ct, n_sys, sys_idx, rank, hidden, dropout, seq_len)
        self.amp_col = amp_col
        self.amp = nn.Linear(rank, 1)
        nn.init.zeros_(self.amp.weight); nn.init.ones_(self.amp.bias)
        self.t = nn.Parameter(torch.as_tensor(np.asarray(t_init), dtype=torch.float32))

    def parts(self, f, X_cond):
        """(FiLM part [B, C], offset part [B, C])."""
        a0 = None
        if self.amp_col:
            f, a0 = f[:, :-1], f[:, -1:]
        h = self.site(f)
        gamma, beta = self.cond(X_cond).chunk(2, -1)
        film = (h[:, None, :] * gamma[None] + beta[None]) @ self.w.weight[0]
        a = self.amp(h) if a0 is None else a0 * self.amp(h)
        return film, a * self.t[None, :]

    def forward(self, f, X_cond, held=None):
        film, off = self.parts(f, X_cond)
        return film + off


def centered(d, mask):
    """Subtract, per site, the mean over the cell types in mask (training cell types covered at the site)."""
    m = mask.float()
    return d - (d * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)


def binom_nll(eta, R, N, mask):
    l = R * nn.functional.logsigmoid(eta) + (N - R) * nn.functional.logsigmoid(-eta)
    return -(l * mask).sum() / (N * mask).sum().clamp_min(1)


USAGE_BINS = np.array([0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .95, .98, .995, 1 + 1e-9])


def ct_offsets(L, N, rows, train_ct, n_iter=30, amp=None):
    """Per-cell-type global offset o(c) of the logit usage L at the given site rows: alternating two-way additive fit
    L(s, c) = a(s) + o(c); a(s) = plain mean of L - o over the training cell types with >= MIN_MEAN spanning reads,
    o(c) = mean of L - a weighted by N / (N + 50) over the rows where c has >= MIN_MEAN spanning reads; o is centred over
    the training cell types. Held-out cell types get their own estimate against the same a(s).
    amp (optional, one value per site): fit L(s, c) = a(s) + amp(s) o(c) instead (weighted least squares for o)."""
    Lr, Nr = L[rows], N[rows]
    cov = Nr >= MIN_MEAN; cm = cov & train_ct[None, :]
    w = np.where(cov, Nr / (Nr + 50.0), 0.0); Lz = np.where(cov, Lr, 0.0)
    am = None if amp is None else np.asarray(amp)[rows][:, None]
    o = np.zeros(L.shape[1])
    for _ in range(n_iter):
        if am is None:
            a = ((Lz - o[None]) * cm).sum(1) / np.maximum(cm.sum(1), 1)
            o = (w * (Lz - a[:, None])).sum(0) / np.maximum(w.sum(0), 1e-9)
        else:
            a = ((Lz - am * o[None]) * cm).sum(1) / np.maximum(cm.sum(1), 1)
            o = (w * am * (Lz - a[:, None])).sum(0) / np.maximum((w * am ** 2).sum(0), 1e-9)
        o = o - o[train_ct].mean()
    return o


def usage_amplitude(L, N, pooled, fit_rows, alt_rows, train_ct, n_outer=5):
    """Offset amplitude as a step function of the pooled usage (USAGE_BINS): per bin, the read-weighted slope of the
    site-centred logit usage on the site-centred o(c) over the fit sites in the bin, alternated with ct_offsets(amp=...)
    on the alternative fit sites; slopes scaled to mean 1 over the alternative fit sites.
    Returns (o, amplitude of every site, slope per bin)."""
    nb = len(USAGE_BINS) - 1
    b_all = np.clip(np.digitize(pooled, USAGE_BINS) - 1, 0, nb - 1)
    o = ct_offsets(L, N, alt_rows, train_ct)
    Lr, Nr = L[fit_rows], N[fit_rows]; cm = (Nr >= MIN_MEAN) & train_ct[None, :]; k = np.maximum(cm.sum(1, keepdims=True), 1)
    w = np.where(cm, Nr / (Nr + 50.0), 0.0)
    d = np.where(cm, Lr, 0.0); d = np.where(cm, d - d.sum(1, keepdims=True) / k, 0.0)
    bf = b_all[fit_rows]
    for _ in range(n_outer):
        oo = np.where(cm, o[None], 0.0); oo = np.where(cm, oo - oo.sum(1, keepdims=True) / k, 0.0)
        beta = np.bincount(bf, (w * d * oo).sum(1), minlength=nb) / np.maximum(np.bincount(bf, (w * oo * oo).sum(1), minlength=nb), 1e-9)
        beta = beta / beta[b_all[alt_rows]].mean()
        o = ct_offsets(L, N, alt_rows, train_ct, amp=beta[b_all])
    return o, beta[b_all], beta


def evaluate(model, F, X_cond, idx, R, N, offset, train_ct, held_ct, dev, hd_mask=None, ct_off=None):
    """ct_off (optional, one value per cell type, or [all sites, cell types]): subtracted from the observed logit usage
    before centring, i.e. the evaluation target is the deviation without the per-cell-type global offset."""
    model.eval()
    with torch.no_grad():
        D = []
        for s in range(0, len(idx), 2048):
            f = torch.as_tensor(F[idx[s:s + 2048]], device=dev)
            D.append(model(f, X_cond, held=torch.as_tensor(held_ct, device=dev)).cpu().numpy())
        D = np.concatenate(D) if D else np.zeros((0, len(train_ct)))
    Ro, No = R[idx], N[idx]
    L = logit_u(Ro, No)
    if ct_off is not None:
        ct_off = np.asarray(ct_off)
        L = L - (ct_off[idx] if ct_off.ndim == 2 else ct_off[None, :])
    cov = No >= MIN_EVAL
    covt = cov & train_ct[None, :]
    ok = covt.sum(1) >= 2
    res = {}
    with np.errstate(all="ignore"):
        mo = np.where(covt, L, np.nan); mp = np.where(covt, D, np.nan)
        obs_mean = np.nanmean(mo, 1, keepdims=True); pred_mean = np.nanmean(mp, 1, keepdims=True)
    Uo = Ro / np.maximum(No, 1)
    obs_u = Uo - np.nanmean(np.where(covt, Uo, np.nan), 1, keepdims=True)
    Dc = D - np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
    Pu = 1 / (1 + np.exp(-(offset[idx][:, None] + Dc)))
    pred_u = Pu - np.nanmean(np.where(covt, Pu, np.nan), 1, keepdims=True)
    subsets = [("", np.ones(len(idx), bool))]
    if hd_mask is not None:
        subsets.append(("high_dtu_genes_", hd_mask[idx]))
    for prefix, rows in subsets:
        for name, cols in (("training_cell_types", train_ct), ("held_out_cell_types", held_ct)):
            sel = cov & cols[None, :] & (ok & rows)[:, None]
            a = (L - obs_mean)[sel]; b = (D - pred_mean)[sel]
            res[prefix + name] = {"corr": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else None, "pairs": int(sel.sum()),
                                  "sites": int(sel.any(1).sum()),
                                  "corr_usage_scale": float(np.corrcoef(obs_u[sel], pred_u[sel])[0, 1]) if len(a) > 2 else None}
    return res, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["interaction", "film", "identity", "system", "offset", "motif", "motif_perm"], required=True)
    ap.add_argument("--inputs", default="embed", choices=["embed", "embed+structure", "structure", "embed+seq", "embed+structure+seq", "embed+geneprof"],
                    help="site inputs: round-1 trunk features, predicted-structure features, or both")
    ap.add_argument("--loss", default="binom", choices=["binom", "mse", "usage"],
                    help="binom: binomial likelihood of capped reads; mse: read-weighted squared error on observed logit deviations; usage: read-weighted squared error on usage itself, prediction sigmoid(offset + deviation)")
    ap.add_argument("--train-sites", default="all", choices=["all", "alt"],
                    help="alt: train only on sites whose pooled usage over training cell types is within [0.02, 0.98]")
    ap.add_argument("--gtex-weight", type=float, default=0.0,
                    help="> 0: add GTEx adult-tissue deviations (training chromosomes of the fit set only) as a second task sharing the site network")
    ap.add_argument("--lowrank-target", type=int, default=0,
                    help="> 0: replace each fit site's observed deviations by their read-weighted projection on the top components of the fit sites' deviation matrix (denoised targets; evaluation still uses raw observations)")
    ap.add_argument("--gene-fraction", type=float, default=1.0,
                    help="< 1: train on a random subset of the fit genes (learning curve); evaluation unchanged")
    ap.add_argument("--labels", default="usage", choices=["usage", "usage_reads"],
                    help="label counts: transcript-based (usage) or junction-read-based (usage_reads)")
    ap.add_argument("--condition", default="rbp_expression.npz",
                    help="condition file in round2/condition/ (same layout as rbp_expression.npz: conditions, z)")
    ap.add_argument("--ct-offset", default="none", choices=["none", "remove", "term"],
                    help="per-cell-type global offset (see the header): none (default), remove it from the target, or model it with a free per-cell-type term outside the RBP pathway (film only)")
    ap.add_argument("--ct-offset-amp", default="none", choices=["none", "usage"],
                    help="with --ct-offset remove/term: usage = the offset's amplitude is a step function of the site's pooled usage (see the header)")
    ap.add_argument("--amp-pooled-file", default="",
                    help="with --ct-offset-amp usage: .npy with one pooled usage per site ('{fold}' in the path is replaced by "
                         "the fold) that places sites in the amplitude bins instead of the observed pooled usage, e.g. a "
                         "prediction from the site features; default: observed pooled usage over training cell types")
    ap.add_argument("--site-usage-input", default="none", choices=["none", "observed"],
                    help="observed: append the logit of the site's observed pooled usage over training cell types (clipped "
                         "to [0.001, 0.999]) as one more site input column, standardized with the others (a check of what "
                         "knowing the evaluation sites' average usage is worth); default none")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    dev = f"cuda:{args.gpu}"
    sites, ct, R, N, Rc, Nc, F, X_cond_np, sys_idx, n_sys = load(args.condition, args.labels)
    if "structure" in args.inputs:
        S = np.load(R2 / "embed/structure_features.npy").astype(np.float32)
        F = S if args.inputs == "structure" else np.concatenate([F, S], 1)
    if "geneprof" in args.inputs:
        # host-gene expression profile over the training cell types (short-read pseudobulk), 20 principal components
        # computed on training cell types only; genes absent from the short-read matrix get zeros
        g = np.load(R2 / "condition/gene_expression.npz", allow_pickle=True); gi = {x: i for i, x in enumerate(g["genes"])}
        E = g["log_cpm"][:len(ct)].T[:, ~ct.held_out.values]; E = E - E.mean(1, keepdims=True)
        U_, S_, Vt_ = np.linalg.svd(E, full_matrices=False); P = E @ Vt_[:20].T
        G = np.zeros((len(sites), 20), np.float32); has = np.array([x in gi for x in sites.gene])
        G[has] = P[[gi[x] for x in sites.gene[has]]]
        F = np.concatenate([F, G], 1)
    seq_len = 0
    if args.inputs.endswith("+seq"):  # sequence codes appended as the last columns; never standardized
        Q = np.load(R2 / "embed/site_seq_400.npy").astype(np.float32); seq_len = Q.shape[1]
        F = np.concatenate([F, Q], 1)
    held_ct = ct.held_out.values.astype(bool); train_ct = ~held_ct
    if args.site_usage_input == "observed":
        assert seq_len == 0, "--site-usage-input needs inputs without +seq"
        pu = np.clip((R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1), 1e-3, 1 - 1e-3)
        F = np.concatenate([F, np.log(pu / (1 - pu))[:, None].astype(np.float32)], 1)
    chrom = sites.chrom.values; split = sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    d_std = F.shape[1] - seq_len
    mu, sd = F[fit, :d_std].mean(0), F[fit, :d_std].std(0) + 1e-6
    F[:, :d_std] = (F[:, :d_std] - mu) / sd
    # fixed offset: observed mean logit usage over training cell types with >= MIN_MEAN spanning reads
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & train_ct[None, :]
    with np.errstate(all="ignore"):
        offset = np.nanmean(np.where(covm, L, np.nan), 1)
    usable = covm.sum(1) >= 2
    # high-difference genes, from training cell types only
    with np.errstate(all="ignore"):
        u = np.where((N >= MIN_EVAL) & train_ct[None, :], R / np.maximum(N, 1), np.nan)
        rng_u = np.nanmax(u, 1) - np.nanmin(u, 1)
    hd_genes = set(sites.gene.values[np.nan_to_num(rng_u) >= 0.2])
    pooled = (R * train_ct[None]).sum(1) / np.maximum((N * train_ct[None]).sum(1), 1)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS)
    fit_sel = fit & usable & (alt if args.train_sites == "alt" else True)
    fit_idx = np.nonzero(fit_sel)[0]; val_idx = np.nonzero(val & usable)[0]; ev_idx = np.nonzero(ev)[0]
    if args.gene_fraction < 1:
        fg = np.unique(sites.gene.values[fit_idx])
        keep_g = set(np.random.default_rng(100 + args.seed).choice(fg, int(round(args.gene_fraction * len(fg))), replace=False))
        fit_idx = fit_idx[np.isin(sites.gene.values[fit_idx], list(keep_g))]
    obs_dev = L - offset[:, None]  # observed deviation from the fixed offset (clipped logits)
    ct_off, oc_site = None, None
    if args.ct_offset != "none":
        o_rows = np.nonzero(fit & usable & alt)[0]
        if args.ct_offset_amp == "usage":
            pooled_amp = pooled
            if args.amp_pooled_file:
                pooled_amp = np.load(args.amp_pooled_file.replace("{fold}", str(args.fold))).astype(np.float64)
                assert pooled_amp.shape == pooled.shape
            ct_off, amp_site, amp_bins = usage_amplitude(L, N, pooled_amp, np.nonzero(fit & usable)[0], o_rows, train_ct)
            print("offset amplitude by pooled-usage bin " + ", ".join(f"[{a:g},{b:g}) {v:.2f}" for a, b, v in zip(USAGE_BINS[:-1], USAGE_BINS[1:], amp_bins)), flush=True)
        else:
            ct_off = ct_offsets(L, N, o_rows, train_ct); amp_site = np.ones(len(L))
        oc_full = amp_site[:, None] * ct_off[None, :]  # [sites, cell types]
        # amp(s) o(c) minus its plain mean over the covered training cell types of each site (what a centred deviation sees)
        oc_site = (oc_full - (oc_full * covm).sum(1, keepdims=True) / np.maximum(covm.sum(1, keepdims=True), 1)).astype(np.float32)
        ct_off_eval = oc_full if args.ct_offset_amp == "usage" else ct_off
        print(f"per-cell-type offsets from {len(o_rows)} fit alternative sites: SD over training cell types "
              f"{ct_off[train_ct].std():.4f}, held-out {ct_off[~train_ct].std():.4f}", flush=True)
        if args.ct_offset == "remove":
            obs_dev = obs_dev - oc_site
        else:
            assert args.design == "film", "--ct-offset term is implemented for the film design"
    if args.lowrank_target > 0:
        k = args.lowrank_target; tr = np.nonzero(train_ct)[0]
        W_ = np.where(covm, N / (N + 50.0), 0.0)[:, tr]; O_ = np.nan_to_num(obs_dev[:, tr])
        well = fit_idx[(covm[fit_idx][:, tr].sum(1) >= 0.8 * len(tr))]
        if len(well) < 200:
            well = fit_idx[np.argsort(-covm[fit_idx][:, tr].sum(1))[:2000]]
        Ow = O_[well] - O_[well].mean(1, keepdims=True)
        V = np.linalg.svd(Ow, full_matrices=False)[2][:k]  # [k, training cell types]
        for s0 in range(0, len(fit_idx), 20000):
            b = fit_idx[s0:s0 + 20000]; w_ = W_[b]
            A = np.einsum("kc,bc,jc->bkj", V, w_, V) + 1e-3 * np.eye(k)[None]
            y = np.einsum("kc,bc->bk", V, w_ * O_[b])
            coef = np.linalg.solve(A, y[..., None])[..., 0]
            obs_dev[np.ix_(b, tr)] = coef @ V
        print(f"low-rank targets: {k} components from {len(well)} well-covered fit sites", flush=True)
    hd = np.isin(sites.gene.values[fit_idx], list(hd_genes))
    pool_hd, pool_all = fit_idx[hd], fit_idx
    print(f"design {args.design} fold {args.fold}: fit sites {len(fit_idx)} (in high-difference genes {hd.sum()}), "
          f"validation {len(val_idx)}, evaluation {len(ev_idx)}", flush=True)

    if args.design.startswith("motif"):
        Mp = np.load(R2 / "embed/motif_profiles.npy").astype(np.float32)  # [sites, K, 5]
        mrbps = [l.strip() for l in open(R2 / "embed/motif_rbps.txt") if l.strip()]
        if args.design == "motif_perm":  # derangement of motif profiles among RBPs (fixed seed 0)
            prng = np.random.default_rng(0)
            while True:
                perm = prng.permutation(len(mrbps))
                if (perm != np.arange(len(mrbps))).all():
                    break
            Mp = Mp[:, perm]
        e_ = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names_ = list(e_["rbp_names"])
        Zm = e_["z"][:len(ct)][:, [names_.index(r) for r in mrbps]]
        F = np.concatenate([F, Mp.reshape(len(F), -1)], 1)
    X_cond = torch.as_tensor(X_cond_np, device=dev)
    if args.design.startswith("motif"):
        model = MotifDeviation(F.shape[1] - Mp.shape[1] * Mp.shape[2], X_cond_np.shape[1], Zm, Mp.shape[2], args.rank, args.hidden, args.dropout).to(dev)
    elif args.ct_offset == "term":
        amp_col = args.ct_offset_amp == "usage"
        if amp_col:
            assert seq_len == 0, "--ct-offset-amp usage with term needs inputs without +seq"
            F = np.concatenate([F, amp_site[:, None].astype(np.float32)], 1)
        model = FilmCtOffset(F.shape[1], X_cond_np.shape[1], len(ct), n_sys, sys_idx, ct_off, args.rank, args.hidden, args.dropout, seq_len, amp_col).to(dev)
    else:
        model = Deviation(args.design, F.shape[1], X_cond_np.shape[1], len(ct), n_sys, sys_idx, args.rank, args.hidden, args.dropout, seq_len).to(dev)
    if args.gtex_weight > 0:
        assert args.design == "film"
        gz = np.load(R2 / "gtex/gtex_counts.npz", allow_pickle=True)
        GR, GN = gz["site_reads"].T.astype(np.float32), gz["span_reads"].T.astype(np.float32)  # [sites, tissues]
        gscale = np.minimum(1.0, CAP / np.maximum(GN, 1)); GNc = GN * gscale
        GL = logit_u(GR, GN); gcovm = GN >= MIN_MEAN
        with np.errstate(all="ignore"):
            goff = np.nanmean(np.where(gcovm, GL, np.nan), 1)
        gpool = (GR * gcovm).sum(1) / np.maximum((GN * gcovm).sum(1), 1)
        g_fit = np.nonzero(fit & (gcovm.sum(1) >= 2) & (gpool >= EPS) & (gpool <= 1 - EPS))[0]
        g_dev = GL - goff[:, None]
        Xg = torch.as_tensor(gz["rbp_z"], device=dev)
        model.gtex_cond = nn.Sequential(nn.Dropout(0.1), nn.Linear(Xg.shape[1], 128), nn.ReLU(), nn.Linear(128, 2 * args.rank)).to(dev)
        model.gtex_w = nn.Linear(args.rank, 1, bias=False).to(dev)
        print(f"GTEx task: {Xg.shape[0]} tissues, {len(g_fit)} fit sites (embryo fit sites {len(fit_idx)})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    train_mask_ct = T(train_ct)

    def batch_loss(idx):
        f = T(F[idx]); r = T(Rc[idx]); nn_ = T(Nc[idx]); off = T(offset[idx].astype(np.float32))
        cov = (nn_ > 0) & train_mask_ct[None, :] & T(covm[idx])
        d = centered(model(f, X_cond), T(covm[idx]))
        if args.ct_offset == "remove" and args.loss != "mse":  # the fixed per-cell-type offset joins the fixed site offset
            off = off[:, None] + T(oc_site[idx])
        else:
            off = off[:, None]
        if args.loss == "usage":
            uo = T((Rc[idx] / np.maximum(Nc[idx], 1e-6)).astype(np.float32)); w = cov.float() * nn_ / (nn_ + 50.0)
            return ((torch.sigmoid(off + d) - uo) ** 2 * w).sum() / w.sum().clamp_min(1)
        if args.loss == "mse":
            t = T(np.nan_to_num(obs_dev[idx]).astype(np.float32)); w = cov.float() * nn_ / (nn_ + 50.0)
            return ((d - t) ** 2 * w).sum() / w.sum().clamp_min(1)
        return binom_nll(off + d, r, nn_, cov.float())

    best, best_state, bad = -np.inf, None, 0  # epochs chosen by the main metric on the validation chromosomes
    steps = max(1, len(fit_idx) // args.batch)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for _ in range(steps):
            idx = np.concatenate([rng.choice(pool_hd, args.batch // 2), rng.choice(pool_all, args.batch // 2)])
            loss = batch_loss(idx)
            if args.gtex_weight > 0:
                gi_ = rng.choice(g_fit, args.batch)
                h_ = model.site(T(F[gi_]))
                gam, bet = model.gtex_cond(Xg).chunk(2, -1)
                dg = centered((h_[:, None, :] * gam[None] + bet[None]) @ model.gtex_w.weight[0], T(gcovm[gi_]))
                nng = T(GNc[gi_]); wg = T(gcovm[gi_]).float() * nng / (nng + 50.0)
                tg = T(np.nan_to_num(g_dev[gi_]).astype(np.float32))
                loss = loss + args.gtex_weight * ((dg - tg) ** 2 * wg).sum() / wg.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([batch_loss(val_idx[s:s + 2048]).item() for s in range(0, len(val_idx), 2048)]))
        vres, _ = evaluate(model, F, X_cond, val_idx, R, N, offset, train_ct, held_ct, dev,
                           ct_off=ct_off_eval if args.ct_offset == "remove" else None)
        vc = vres["training_cell_types"]["corr"]
        print(f"  epoch {ep + 1}: validation loss {vl:.5f}, validation deviation correlation {vc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vc > best + 1e-4:
            best, bad = vc, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; best_ep = ep + 1
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    hd_all = np.isin(sites.gene.values, list(hd_genes))
    res, D = evaluate(model, F, X_cond, ev_idx, R, N, offset, train_ct, held_ct, dev, hd_mask=hd_all)
    out = dict(design=args.design, inputs=args.inputs, fold=args.fold, seed=args.seed, best_epoch=best_ep, validation_corr=best, **res)
    if args.ct_offset == "remove":
        out["offset_removed_target"] = evaluate(model, F, X_cond, ev_idx, R, N, offset, train_ct, held_ct, dev, ct_off=ct_off_eval)[0]
    od = R2 / "runs"; od.mkdir(exist_ok=True)
    name = f"{args.design}_{args.inputs}_fold{args.fold}_seed{args.seed}{args.tag}"
    if ct_off is not None:
        out["ct_offset"] = args.ct_offset
        np.save(od / f"{name}_ctoff.npy", ct_off)
        if args.ct_offset_amp == "usage":
            out["ct_offset_amp"] = "usage"; out["usage_bins"] = USAGE_BINS.tolist(); out["amplitude_by_bin"] = amp_bins.tolist()
            if args.amp_pooled_file:
                out["amp_pooled_file"] = args.amp_pooled_file
            np.save(od / f"{name}_ctamp.npy", amp_site.astype(np.float32))
    (od / f"{name}.json").write_text(json.dumps(out, indent=1))
    np.save(od / f"{name}_pred.npy", D.astype(np.float16)); np.save(od / f"{name}_idx.npy", ev_idx)
    torch.save(best_state, od / f"{name}.pt")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
