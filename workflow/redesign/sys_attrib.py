#!/usr/bin/env python3
"""Gene contributions to the system deviations of sys_train.py film models (closed form, as attrib_lib.py).

The film deviation is D(i, c) = [h_i, 1] . g(x_c), h_i = site net (rank 32), g(x) = [gamma(P x) * w, beta(P x) . w]
(33 numbers that depend only on the system's standardized expression vector x_c over the 752 input genes; P = the
fixed projection of --cond-pcs, identity without it). Integrated gradients of g from the base x = 0 (the mean
training system, the standardization centre) along the straight path give M(c) [33, 752] with
sum_r M(c)[:, r] = g(x_c) - g(0). The contribution of gene r to the centred deviation of site i in system c
(D minus its mean over the training systems) is [h_i, 1] @ (M(c) - mean over training systems c' of M(c'))[:, r],
and these sum over genes to the centred deviation exactly, up to the integration error (checked).
Usage (library): load(path, dev) -> (model, X, trs, proj); site_vectors(model, F_std); centred_ig(model, X, trs)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sys_train import Model, R2, condition_file  # noqa: E402


def load(path, dev):
    d = torch.load(path, map_location=dev, weights_only=False); c = d["config"]
    assert c["design"] == "film"
    e = np.load(condition_file(c), allow_pickle=True); lc = e["log_cpm"][145:160].astype(np.float32)
    m = Model("film", len(d["mu"]), lc.shape[1], c["rank"], c["hidden"], c["dropout"], c["cond"]).to(dev)
    m.load_state_dict(d["state"]); m.eval()
    X = ((lc - d["mu_c"]) / d["sd_c"]).astype(np.float32)  # unprojected standardized expression [15, 752]
    proj = d.get("proj")
    return m, X, d["train_systems"], proj, d


def g_fn(model, proj, dev):
    w = model.w.weight[0]; P = None if proj is None else torch.as_tensor(proj, device=dev)
    def g(x):
        gamma, beta = model.cond(x if P is None else x @ P).chunk(2, -1)
        return torch.cat([gamma * w, (beta * w).sum(-1, keepdim=True)], -1)
    return g


@torch.no_grad()
def site_vectors(model, F_std, dev, bs=8192):
    out = []
    for s in range(0, len(F_std), bs):
        h = model.site(torch.as_tensor(F_std[s:s + bs], device=dev))
        out.append(torch.cat([h, torch.ones_like(h[:, :1])], 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def ig(model, X, proj, dev, steps=64, power=1):
    """[15, 33, G]: integrated-gradient matrices from the base 0 (midpoint rule). power > 1 substitutes alpha = t**power,
    which puts more points near the base; needed when the condition network has a LayerNorm (plan entry 39: its output
    changes sharply close to the base, and 64 even steps leave the contributions 2.5x the deviation off their sum).
    power = 1 is the original rule exactly."""
    g = g_fn(model, proj, dev); Xt = torch.as_tensor(X, device=dev)
    J = torch.zeros(X.shape[0], 33, X.shape[1], device=dev, dtype=torch.float64)
    for t in (np.arange(steps) + 0.5) / steps:
        J += torch.func.vmap(torch.func.jacrev(g))(float(t ** power) * Xt).detach().double() * (power * t ** (power - 1) / steps)
    return (J * Xt.double()[:, None, :]).cpu().numpy()


def centred_ig(model, X, trs, proj, dev, steps=64, power=1):
    M = ig(model, X, proj, dev, steps, power)
    return M - M[trs].mean(0, keepdims=True)


def g_values(model, X, proj, dev):
    with torch.no_grad():
        return g_fn(model, proj, dev)(torch.as_tensor(X, device=dev)).cpu().numpy().astype(np.float64)


def completeness_error(model, X, trs, proj, Mc, H, dev):
    """Max abs difference between the summed contributions and the centred deviation, and the mean abs deviation."""
    G = g_values(model, X, proj, dev); D = H @ G.T; Dc = D - D[:, trs].mean(1, keepdims=True)
    S = np.einsum("ik,ckr->ic", H, Mc)
    return float(np.abs(S - Dc).max()), float(np.abs(Dc).mean())
