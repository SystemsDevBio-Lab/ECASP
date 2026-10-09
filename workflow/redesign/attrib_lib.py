#!/usr/bin/env python3
"""Gradient attributions of the FiLM deviation part over the condition vector, in closed form.

The FiLM deviation is D(i, c) = [h_i, 1] . g(x_c), with h_i = site net(f_i) (rank 32) and
g(x) = [gamma(x) * w, beta(x) . w] (33 numbers that depend only on the condition vector x of cell type c).
So every gradient over the condition is a site vector times a per-cell-type matrix:
  local gradient       dD(i, c)/dx_c          = [h_i, 1] @ J(c),           J(c) = dg/dx at x_c          [33, d_cond]
  integrated gradients IG_r(i, c) from base b = [h_i, 1] @ M(c),           M(c)[k, r] = (x_c - b)_r * mean over the
                                                                           straight path b -> x_c of dg_k/dx_r
Completeness: sum_r IG_r(i, c) = D(i, c) - D(i, b). Centred deviations Dc(i, c) = D(i, c) - mean over the covered
training cell types c' of D(i, c') get the centred attribution [h_i, 1] @ (M(c) - mean_c' M(c')), which sums to Dc(i, c)
exactly, whatever the baseline.
The condition vector is [system z-scores, cell-type z-scores minus system z-scores]; a gene's total attribution is the
sum of its two entries (rbp_level below).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import Deviation, FOLDS  # noqa: E402


def standardized_features(F, sites, fold):
    """Site features standardized exactly as round2_train.py did for this fold (fold -1: final models)."""
    chrom, split = sites.chrom.values, sites.split.values
    fit = (split == "train") & ~np.isin(chrom, FOLDS[fold]) if fold >= 0 else split == "train"
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    return ((F - mu) / sd).astype(np.float32)


def load_film(path, d_site, d_cond, n_ct, n_sys, sys_idx, dev):
    m = Deviation("film", d_site, d_cond, n_ct, n_sys, sys_idx).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev)); m.eval()
    return m


@torch.no_grad()
def site_h(model, Fs, idx, dev, bs=8192):
    """[len(idx), 33]: site vectors [h_i, 1]."""
    out = []
    for s in range(0, len(idx), bs):
        h = model.site(torch.as_tensor(Fs[idx[s:s + bs]], device=dev))
        out.append(torch.cat([h, torch.ones_like(h[:, :1])], 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def g_fn(model):
    w = model.w.weight[0]
    def g(x):
        gamma, beta = model.cond(x).chunk(2, -1)
        return torch.cat([gamma * w, (beta * w).sum(-1, keepdim=True)], -1)
    return g


def g_values(model, X_cond, dev):
    with torch.no_grad():
        return g_fn(model)(torch.as_tensor(X_cond, device=dev)).cpu().numpy().astype(np.float64)  # [C, 33]


def local_jacobian(model, X_cond, dev):
    """[C, 33, d_cond]: dg/dx at each cell type's own condition vector."""
    g = g_fn(model); X = torch.as_tensor(X_cond, device=dev)
    J = torch.func.vmap(torch.func.jacrev(g))(X)
    return J.detach().cpu().numpy().astype(np.float64)


def ig_matrices(model, X_cond, base, dev, steps=64):
    """[C, 33, d_cond]: M(c) for integrated gradients from base (midpoint rule on the straight path)."""
    g = g_fn(model); X = torch.as_tensor(X_cond, device=dev); b = torch.as_tensor(base, device=dev).reshape(1, -1)
    Jbar = torch.zeros(X.shape[0], 33, X.shape[1], device=dev, dtype=torch.float64)
    for a in (np.arange(steps) + 0.5) / steps:
        Jbar += torch.func.vmap(torch.func.jacrev(g))(b + float(a) * (X - b)).detach().double() / steps
    return (Jbar * (X - b).double()[:, None, :]).cpu().numpy()


def rbp_level(A, n_genes):
    """Sum the system entry and the cell-type-minus-system entry of each gene: [..., 2 n] -> [..., n]."""
    return A[..., :n_genes] + A[..., n_genes:]


def check_completeness(model, H, X_cond, base, M, dev, cov=None):
    """Max abs error of sum_r IG against D(i, c) - D(i, b) on the given site vectors (all cell types)."""
    G = g_values(model, X_cond, dev); gb = g_values(model, base.reshape(1, -1), dev)[0]
    D = H @ G.T; Db = H @ gb
    S = np.einsum("ik,ckr->ic", H, M)
    return float(np.abs(S - (D - Db[:, None])).max()), float(np.abs(D).mean())
