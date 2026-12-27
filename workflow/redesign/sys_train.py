#!/usr/bin/env python3
"""System-scale deviation model on junction-read labels (ECASP_IMPROVEMENT_PLAN_zh.md, section 1, items 27-34).

Same model family as round2_rl_train.py --systems-only, rewritten so that site inputs, the structure of the deviation
part, the condition network and the stopping rule can be varied, and so that a run saves everything variant scoring
needs.

Data: junction-read counts of the 15 developmental systems (usage_reads/counts.npz rows 145-159); condition = log CPM
of the paper's input genes (condition/paper755.npz), standardized over the run's training systems.
Usage logit of site s in system c = offset_s + D(s, c) - (read-weighted mean of D(s, .) over the training systems),
offset_s = logit of the site's pooled usage over the training systems (fixed). Binomial likelihood of the reads using
the site among informative reads, counts capped at --cap per pair.
Fit sites: training-split sites outside the fold's held-out chromosomes, pooled usage 0.02-0.98 (--fit-range widens
it; --alt-frac fixes the share of alternative sites per batch), reads in >= 2 training systems. Selection: every --eval-every steps on the validation chromosomes, by the held-out binomial
log-likelihood gain over the pooled usage (--select ll, default); --rank-loss adds a within-site ranking loss and
--switch-frac oversamples sites that switch between training systems (plan entry 60, after Splice Ninja) or by the deviation correlation at >= 50 reads
(--select corr, the old rule); stop after --patience evaluations without improvement.

Designs (--design):
  film     D = sum_k w_k (h_k gamma_k(x_c) + beta_k(x_c)), h = MLP(site inputs) (the current model)
  offset   D = b(x_c): one shift per system, no site input (baseline)
  group    exon-end group of the site and its strongest same-class competitor within +-50 nt (inputs embed comp50,
           feat_competitor.py): D_i = (D_I + pi_k (s_i - s_k)) / (1 - u_i). D_I = FiLM of the stronger member (by
           stage-1 probability; its 384 features and the 7 pair scalars) = inclusion part shared by the end;
           s = FiLM of a member's own features and logit stage-1 probability (one network for both members) = choice
           part; pi_k = baseline share of the competitor, u_c / (u_i + u_c) with u = calibrated stage-1 level
           (sys_score.Calibration), 0 without a competitor; u_i = the site's pooled usage (clipped 0.02-0.95).
           First-order form of usage = inclusion x share in logit space: a minor site gets the mirror of its major's
           choice term, a site without a competitor reduces to the film design on the stronger member.
           --pi observed (inputs embed nb50, feat_neighbour.py): the partner is the most-read observed same-type site
           within +-50 nt instead of a stage-1 position, pi_k = u_k / (u_i + u_k) and the stronger member come from
           pooled usage over the training systems (clipped at 0.005); at scoring time a cryptic member has no
           observed usage and takes its calibrated stage-1 level. --oversample k draws sites with a partner k times
           as often.
Condition network (--cond): mlp (Dropout 0.1, Linear(G, 128), ReLU, Linear(128, 2 rank)) or linear
(Linear(G, 2 rank); with a linear first layer every system's deviation is an exact sum of per-gene terms).
--cond-pcs k: the standardized expression vector is first projected (fixed, in gene space) onto the span of the top k
principal axes of the training systems' vectors, x -> V_k V_k' x. With 15 systems the training vectors span at most
14 directions, so k = 14 leaves every training input unchanged; the projection only removes the directions that no
system occupies, whose first-layer weights are arbitrary, so that per-gene contributions (gradients with respect to
the genes) are determined by the data. k < 14 also drops the low-variance axes.
--cond-span anchored (plan supplement 2026-10-16, after entry 86): the projection is onto the span of the training
systems' centred standardized vectors (at most systems - 1 directions) PLUS the unit vector of every gene whose
knockdown anchors enter the loss (the RBPs of the usable, non-excluded experiments; needs --anchors > 0). On that
subspace P is the identity, so every training system's input (P x_c = x_c) and every simulated knockdown
(P (x_c + dz e_r) = x_c + dz e_r, since e_r is in the span) reach the condition network unchanged. The code uses this
exactly: training units' inputs and the simulated knockdowns are not multiplied by P at all (float32 rounding of P x
would otherwise perturb the inputs by ~1e-5 and the deterministic training amplifies that into weight differences of
0.1), so a plain-fold run is bit-identical to the unprojected run with the same seed. What the projection
changes is (1) the input of a held-out system, which loses its component outside the span, and (2) the per-gene
attributions (sys_attrib.py), whose gradients are P times the network's gradient and so no longer contain the
first-layer components that no training input or anchor ever updated. The json records the span rank and the
largest deviation of P from the identity on the training systems and on the anchored genes.

Evaluation on the fold's held-out chromosomes (training-split sites): deviation correlation (centred clipped logits,
pairs >= 150 and >= 50 reads) over all sites and over minor sites (pooled usage < 0.2); with --holdout-system the
held-out system's column; the held-out binomial log-likelihood gain. --holdout-group holds out every system of one of
the supervisor's six groups (BOSS6, plan entry 84) instead; the run name then carries _hog<group without spaces>.
Outputs (R2/sysruns/<name>.*): json (config and metrics), pred.npy (held-out sites x 15, float16, uncentred D),
idx.npy, pt (state dict, input standardization, config).
--unit celltype trains on the 145 cell types and saves the systems' predictions (plan entry 61).
Plan entry 74 (all off by default): --mix-n M adds M random convex mixtures of two training units per step (expression
mixed in CPM space, reads mixed with the same weight, extra binomial columns centred like the real ones, --mix-alpha
Beta parameter of the weight, --mix-w loss weight); --cond-noise s adds N(0, s^2) to the standardized expression of the
training units each step (re-projected when --cond-pcs is on); --cond kernel replaces the condition network by a
similarity-weighted average of free per-training-unit FiLM parameters (Gaussian kernel on the mean squared
standardized distance per gene, --kernel-bw = squared bandwidth), so an unseen system always gets a convex combination
of the training units' parameters.
Usage: python sys_train.py --fold 0 --seed 1 --gpu 0 [--holdout-system neuron] [--unit celltype] [--tag x]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import FOLDS, R2  # noqa: E402

EPS = 0.02
SYS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb", "neural progenitor",
       "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
OUT = R2 / "sysruns"
BOSS6 = {"mesoderm": ["IM", "head mesoderm", "somite", "somatic LPM", "splanchnic LPM", "limb"], "craniofacial and epidermis": ["craniofacial", "epidermis"],
         "endoderm": ["endoderm"], "neural": ["neural progenitor", "neuron", "sensory neuron", "schwann"], "blood": ["blood"], "endothelium": ["endothelium"]}


def lg(R, N):
    p = np.clip(R / np.maximum(N, 1), EPS, 1 - EPS); return np.log(p / (1 - p))


def corr_metric(R, N, D, offset, train_cols, cols, MIN, rows=None):
    """Correlation of centred clipped logit deviations with centred predictions over pairs with >= MIN reads in cols;
    centring over the covered training systems (round2_rl_train.score)."""
    if rows is not None:
        R, N, D, offset = R[rows], N[rows], D[rows], offset[rows]
    L = lg(R, N); cov = N >= MIN; covt = cov & train_cols[None]; ok = covt.sum(1) >= 2
    with np.errstate(all="ignore"):
        om = np.nanmean(np.where(covt, L, np.nan), 1, keepdims=True); pm = np.nanmean(np.where(covt, D, np.nan), 1, keepdims=True)
    sel = cov & cols[None] & ok[:, None]
    if sel.sum() < 3:
        return {"corr": None, "pairs": int(sel.sum())}
    return {"corr": float(np.corrcoef((L - om)[sel], (D - pm)[sel])[0, 1]), "pairs": int(sel.sum())}


def ll_gain(R, N, D, offset, train_cols, cols):
    """Mean over reads (x1000 nats) of log p_model - log p_pooled at pairs in cols with >= 1 read; D centred by the
    read-weighted mean over training systems."""
    w = N * train_cols[None]
    Dc = D - (D * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1e-6)
    eta = offset[:, None] + Dc; eta0 = np.repeat(offset[:, None], D.shape[1], 1)
    lsig = lambda x: -np.logaddexp(0, -x)  # noqa: E731
    l1 = R * lsig(eta) + (N - R) * lsig(-eta); l0 = R * lsig(eta0) + (N - R) * lsig(-eta0)
    m = (N > 0) & cols[None]
    return float(1000 * ((l1 - l0) * m).sum() / max((N * m).sum(), 1))


class SiteNet(nn.Module):
    def __init__(self, d_in, d_out, hidden, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, d_out))

    def forward(self, f):
        return self.net(f)


class KernelCond(nn.Module):
    """FiLM parameters of a condition = Gaussian-kernel-weighted average of free parameters of the training units
    (plan entry 74): weights softmax(-d2 / (2 bw2)) over the training units, d2 = mean over genes of the squared
    difference of the standardized (projected) expression; a condition outside the training range gets a convex
    combination of the training units' parameters instead of an extrapolation."""

    def __init__(self, Xtr, d_out, bw2):
        super().__init__()
        self.register_buffer("Xtr", torch.as_tensor(Xtr)); self.bw2 = bw2
        self.P = nn.Parameter(torch.randn(Xtr.shape[0], d_out) * 0.01)

    def forward(self, X):
        d2 = ((X[:, None, :] - self.Xtr[None]) ** 2).mean(-1)  # [C, U]
        return torch.softmax(-d2 / (2 * self.bw2), 1) @ self.P


def condition_file(config):
    """Expression input file of a run (old runs have no 'condition' key: paper755)."""
    return R2 / f"condition/{config.get('condition', 'paper755')}.npz"


class Model(nn.Module):
    def __init__(self, design, d_site, d_cond, rank, hidden, p_site, cond, aux=False, Xtr=None, bw2=0.5, p_cond=0.1, init_std=0.0):
        super().__init__()
        self.design = design
        if design == "offset":
            self.cond = nn.Sequential(nn.Linear(d_cond, 64), nn.ReLU(), nn.Linear(64, 1)) if cond == "mlp" else nn.Linear(d_cond, 1)
            return
        self.site = SiteNet(d_site, rank, hidden, p_site)
        if cond == "mlp_ln":  # plan entry 39: the submitted model's ExpressionFiLM (LayerNorm on the hidden layer, small last-layer init)
            self.cond = nn.Sequential(nn.Linear(d_cond, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2 * rank))
            nn.init.normal_(self.cond[-1].weight, 0.0, 0.02); nn.init.normal_(self.cond[-1].bias, 0.0, 0.02)
        elif cond == "mlp_lnonly":  # plan entry 39 ablation: the mlp network with only a LayerNorm after the first linear layer
            self.cond = nn.Sequential(nn.Dropout(p_cond), nn.Linear(d_cond, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 2 * rank))
            if init_std > 0:  # 2026-11-18 strategy C: the submitted model's small last-layer init
                nn.init.normal_(self.cond[-1].weight, 0.0, init_std); nn.init.normal_(self.cond[-1].bias, 0.0, init_std)
        else:
            self.cond = (nn.Sequential(nn.Dropout(0.1), nn.Linear(d_cond, 128), nn.ReLU(), nn.Linear(128, 2 * rank)) if cond == "mlp"
                         else KernelCond(Xtr, 2 * rank, bw2) if cond == "kernel" else nn.Linear(d_cond, 2 * rank))
        self.w = nn.Linear(rank, 1, bias=False)
        if aux:  # auxiliary pooled-usage head (--aux-level > 0); not saved, the deviation does not use it
            self.lev = nn.Linear(rank, 1)

    def forward(self, f, X):
        if self.design == "offset":
            return self.cond(X)[:, 0][None, :].expand(f.shape[0], -1)
        gamma, beta = self.cond(X).chunk(2, -1)
        h = self.site(f)
        return (h[:, None, :] * gamma[None] + beta[None]) @ self.w.weight[0]


class GroupModel(nn.Module):
    """design group; inputs [own 384 | comp 384 | 7 scalars (logit own p, logit comp p, ...)] standardized, plus
    per-site raw pi_k, stronger-member flag and pooled usage passed separately."""

    def __init__(self, d_cond, rank, hidden, p_site, cond, amp=True):
        super().__init__()
        self.amp = amp
        self.incl = Model("film", 384 + 7, d_cond, rank, hidden, p_site, cond)
        self.choice = Model("film", 385, d_cond, rank, hidden, p_site, cond)

    def forward(self, f, X, extra):
        own, comp, sc = f[:, :384], f[:, 384:768], f[:, 768:775]
        pik, own_stronger, u = extra[:, 0:1], extra[:, 1:2], extra[:, 2:3]
        strong = own_stronger * own + (1 - own_stronger) * comp
        DI = self.incl(torch.cat([strong, sc], 1), X)
        so = self.choice(torch.cat([own, sc[:, 0:1]], 1), X); sk = self.choice(torch.cat([comp, sc[:, 1:2]], 1), X)
        return (DI + pik * (so - sk)) / ((1 - u) if self.amp else 1.0)


def group_extra(fold, raw_scal, pooled):
    """[sites, 3]: competitor share pi_k, own-is-stronger flag, pooled usage clipped 0.02-0.95."""
    from sys_score import Calibration
    cal = Calibration(fold)
    p_own = 1 / (1 + np.exp(-raw_scal[:, 0])); p_comp = 1 / (1 + np.exp(-raw_scal[:, 1])); has = raw_scal[:, 4] > 0.5
    lev = lambda p: 1 / (1 + np.exp(-cal(p)))  # noqa: E731
    uo, uc = lev(p_own), lev(p_comp)
    pik = np.where(has, uc / (uo + uc), 0.0)
    return np.stack([pik, (p_own >= p_comp) | ~has, np.clip(pooled, EPS, 0.95)], 1).astype(np.float32)


def group_extra_observed(pooled, W=50):
    """[sites, 3] as group_extra, partner = observed neighbour site (feat_neighbour.py), shares from pooled usage."""
    nb = pd.read_csv(R2 / f"features/nb{W}_meta.tsv", sep="\t").nb_site_index.values; has = nb >= 0
    u = np.clip(pooled, 0.005, 1.0); uk = np.where(has, u[np.maximum(nb, 0)], 0.0)
    pik = np.where(has, uk / (u + uk), 0.0)
    return np.stack([pik, (u >= uk) | ~has, np.clip(pooled, EPS, 0.95)], 1).astype(np.float32)


def load_inputs(names):
    """Site inputs: 'embed' = the 384 trunk features; any other name = R2/features/<name>.npy [sites, d]."""
    parts = []
    for nm in names:
        if nm == "embed":
            parts.append(np.load(R2 / "embed/site_features.npy").reshape(-1, 384).astype(np.float32))
        else:
            parts.append(np.load(R2 / f"features/{nm}.npy").astype(np.float32))
    return np.concatenate(parts, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0, help="-1: train on all training chromosomes, evaluate on test chromosomes")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--design", default="film", choices=["film", "offset", "group"])
    ap.add_argument("--cond", default="mlp", choices=["mlp", "mlp_ln", "mlp_lnonly", "linear", "kernel"], help="mlp_ln: the submitted ExpressionFiLM; mlp_lnonly: mlp with a LayerNorm after the first linear layer (plan entry 39)")
    ap.add_argument("--kernel-bw", type=float, default=0.5, help="--cond kernel: squared bandwidth of the Gaussian kernel on the mean squared standardized distance per gene (plan entry 74)")
    ap.add_argument("--mix-n", type=int, default=0, help="mixtures of two training units added per step as extra condition columns (plan entry 74); 0: off")
    ap.add_argument("--mix-alpha", type=float, default=1.0, help="Beta(a, a) distribution of the mixing weight (1: uniform)")
    ap.add_argument("--mix-w", type=float, default=1.0, help="weight of the mixtures' binomial loss")
    ap.add_argument("--condition", default="paper755", help="expression input file round2/condition/<name>.npz (2026-11-18: rbp458nova2 = Fig. 4's 458 RBPs with SRRM3 -> NOVA2 plus the 349 markers)")
    ap.add_argument("--cond-dropout", type=float, default=0.1, help="--cond mlp_lnonly: dropout on the condition input genes (2026-11-18 strategy D)")
    ap.add_argument("--cond-init-std", type=float, default=0.0, help="--cond mlp_lnonly: SD of a small normal init of the last condition layer; 0: default init (2026-11-18 strategy C)")
    ap.add_argument("--cond-noise", type=float, default=0.0, help="SD of Gaussian noise added to the training units' standardized expression each step (plan entry 74); 0: off")
    ap.add_argument("--inputs", nargs="+", default=["embed"])
    ap.add_argument("--holdout-system", default="")
    ap.add_argument("--holdout-group", default="", choices=[""] + list(BOSS6), help="plan entry 84: hold out every system of this group")
    ap.add_argument("--unit", default="system", choices=["system", "celltype"], help="training samples: the 15 systems, or the 145 cell types with >= 200 cells (plan entry 61); predictions are always saved for the 15 systems, by feeding the systems' expression")
    ap.add_argument("--no-amp", action="store_true", help="design group: no 1 / (1 - u) factor")
    ap.add_argument("--pi", default="stage1", choices=["stage1", "observed"], help="design group: partner and shares from stage-1 or observed sites")
    ap.add_argument("--oversample", type=float, default=1.0, help="design group: sampling weight of sites with a partner")
    ap.add_argument("--cond-permute", type=int, default=0, help="control: permute the 15 systems' expression vectors among systems with this seed (0: no)")
    ap.add_argument("--anchors", type=float, default=0.0, help="plan entry 78: weight of the RBP knockdown anchor loss (kd_anchors.py; 1 - Pearson correlation of predicted and measured changes within each sampled experiment, as round2_rl_train.py); needs --cond-pcs 0 and the film/mlp design")
    ap.add_argument("--anchor-dir", default="kd_anchors", help="folder under round2 with anchors.npz and experiments.tsv; kd_anchors_r368 = the experiments whose RBP is in rbp368rec (kd_anchors_subset.py, 2026-11-25)")
    ap.add_argument("--anchor-E", type=int, default=16, help="experiments per step"); ap.add_argument("--anchor-m", type=int, default=32, help="significant and all anchors per experiment per step")
    ap.add_argument("--anchor-exclude-frac", type=float, default=0.0, help="plan entry 80: hold this fraction of the ENCODE experiments out of the anchor loss (chosen with --anchor-exclude-seed; the excluded experiment indices are saved in the json)")
    ap.add_argument("--anchor-exclude-seed", type=int, default=1)
    ap.add_argument("--cond-genes", default="all", choices=["all", "rbp", "nonrbp"], help="plan entry 77: condition genes restricted to the 346 RBPs or to the 406 non-RBP (marker) genes of the paper's input set")
    ap.add_argument("--fit-range", nargs=2, type=float, default=[EPS, 1 - EPS], help="pooled-usage range of the fit and validation sites (default: alternative sites only)")
    ap.add_argument("--alt-frac", type=float, default=-1, help="with a wider --fit-range: fraction of each batch drawn from alternative sites (pooled 0.02-0.98); -1: uniform over fit sites")
    ap.add_argument("--aux-level", type=float, default=0.0, help="weight of an auxiliary head predicting the site's pooled usage from the site network (sequence only; the observed level is a target, never an input)")
    ap.add_argument("--cond-pcs", type=int, default=0, help="project the condition input onto the top k principal axes of the training systems (0: no projection)")
    ap.add_argument("--cond-span", default="none", choices=["none", "anchored"], help="anchored: project the condition input onto the span of the training systems' centred vectors plus the unit directions of the genes with usable knockdown anchors (see the module docstring); needs --anchors > 0 and --cond-pcs 0")
    ap.add_argument("--rank-loss", type=float, default=0.0, help="weight of a within-site ranking loss over training-system pairs (Splice Ninja): mean of relu(-(D_a - D_b)) x (u_a - u_b) over pairs with u_a - u_b >= --rank-diff and >= --rank-min-reads reads in both")
    ap.add_argument("--rank-diff", type=float, default=0.15); ap.add_argument("--rank-min-reads", type=float, default=100)
    ap.add_argument("--switch-frac", type=float, default=-1, help="fraction of each batch drawn from fit sites whose usage range over training systems with >= --switch-min-reads reads is >= --switch-range (-1: no oversampling)")
    ap.add_argument("--switch-range", type=float, default=0.2); ap.add_argument("--switch-min-reads", type=float, default=100)
    ap.add_argument("--rank", type=int, default=32); ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--cond-wd", type=float, default=-1, help="weight decay of the condition network (default: --wd)")
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--cap", type=float, default=500.0)
    ap.add_argument("--max-steps", type=int, default=12000); ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=20); ap.add_argument("--select", default="ll", choices=["ll", "corr"])
    ap.add_argument("--save-all", action="store_true", help="also save predictions for every site (for variant scoring and diagnostics)")
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); dev = f"cuda:{args.gpu}"
    t0 = time.time()
    sites = pd.read_csv(R2 / "usage/sites.tsv", sep="\t"); chrom, split = sites.chrom.values, sites.split.values
    if args.fold >= 0:
        fit = (split == "train") & ~np.isin(chrom, FOLDS[args.fold]); ev = (split == "train") & np.isin(chrom, FOLDS[args.fold])
    else:
        fit = split == "train"; ev = split == "test"
    val = split == "validation"
    F = load_inputs(args.inputs); mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6; F = ((F - mu) / sd).astype(np.float32)
    z = np.load(R2 / "usage_reads/counts.npz")
    rows = slice(145, 160) if args.unit == "system" else slice(0, 145)
    unit_sys = np.arange(15) if args.unit == "system" else np.array([SYS.index(x) for x in pd.read_csv(R2 / "cell_types.tsv", sep="\t").system])
    R, N = z["site_reads"][rows].T.astype(np.float32), z["span_reads"][rows].T.astype(np.float32)
    Rsys, Nsys = z["site_reads"][145:160].T.astype(np.float32), z["span_reads"][145:160].T.astype(np.float32)
    nu = R.shape[1]; trs = np.ones(nu, bool); trs_sys = np.ones(15, bool)
    assert not (args.holdout_system and args.holdout_group)
    HO = BOSS6[args.holdout_group] if args.holdout_group else [args.holdout_system] if args.holdout_system else []
    for h in HO:
        trs[unit_sys == SYS.index(h)] = False; trs_sys[SYS.index(h)] = False
    pooled = (R * trs).sum(1) / np.maximum((N * trs).sum(1), 1)
    offset = np.log(np.clip(pooled, EPS, 1 - EPS) / (1 - np.clip(pooled, EPS, 1 - EPS))).astype(np.float32)
    alt = (pooled >= EPS) & (pooled <= 1 - EPS); has = ((N > 0) & trs).sum(1) >= 2
    inr = (pooled >= args.fit_range[0]) & (pooled <= args.fit_range[1])
    fit_idx = np.nonzero(fit & inr & has)[0]; val_idx = np.nonzero(val & alt & has)[0]; ev_idx = np.nonzero(ev)[0]  # selection always on alternative sites
    e = np.load(condition_file(vars(args)), allow_pickle=True); lc = e["log_cpm"][rows].astype(np.float32); lc_sys = e["log_cpm"][145:160].astype(np.float32)
    if args.cond_genes != "all":  # plan entry 77
        gm = e["is_rbp"].astype(bool) if args.cond_genes == "rbp" else ~e["is_rbp"].astype(bool); lc, lc_sys = lc[:, gm], lc_sys[:, gm]
        print(f"condition genes: {args.cond_genes}, {int(gm.sum())} of {len(gm)}", flush=True)
    if args.cond_permute:  # control: each system gets another system's expression vector (a derangement)
        pr = np.random.default_rng(args.cond_permute)
        while True:
            perm = pr.permutation(nu)
            if (perm != np.arange(nu)).all():
                break
        lc = lc[perm]
    mu_c, sd_c = lc[trs].mean(0), lc[trs].std(0); sd_c[sd_c < 1e-6] = 1.0; Z = ((lc - mu_c) / sd_c).astype(np.float32)
    Zsys = Z if args.unit == "system" else ((lc_sys - mu_c) / sd_c).astype(np.float32)
    proj = None
    if args.cond_pcs > 0:
        k = min(args.cond_pcs, int(trs.sum()) - 1)  # centred training vectors span at most (systems - 1) directions
        V = np.linalg.svd(Z[trs].astype(np.float64), full_matrices=False)[2][:k].T  # [G, k]
        proj = (V @ V.T).astype(np.float32); Z = (Z @ proj).astype(np.float32); Zsys = (Zsys @ proj).astype(np.float32)
    scale = np.minimum(1.0, args.cap / np.maximum(N, 1)); Rc, Nc = R * scale, N * scale
    T = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    if args.design == "group":
        if args.pi == "observed":
            assert args.inputs == ["embed", "nb50"], "design group --pi observed needs --inputs embed nb50"
            EX = group_extra_observed(pooled)
        else:
            assert args.inputs == ["embed", "comp50"], "design group needs --inputs embed comp50"
            EX = group_extra(args.fold, load_inputs(["comp50"])[:, 384:391], pooled)
        model = GroupModel(Z.shape[1], args.rank, args.hidden, args.dropout, args.cond, amp=not args.no_amp).to(dev)
    else:
        EX = np.zeros((len(sites), 3), np.float32)
        model = Model(args.design, F.shape[1], Z.shape[1], args.rank, args.hidden, args.dropout, args.cond, aux=args.aux_level > 0, p_cond=args.cond_dropout, init_std=args.cond_init_std,
                      Xtr=Z[trs], bw2=args.kernel_bw).to(dev)
    fwd = (lambda f, X_, ix: model(f, X_, T(EX[ix]))) if args.design == "group" else (lambda f, X_, ix: model(f, X_))
    if args.anchors > 0:  # plan entry 78: knockdown anchors (training chromosomes only; experiments whose matched units are held out are dropped)
        assert args.design == "film" and args.cond in ("mlp", "mlp_ln", "mlp_lnonly") and args.cond_genes == "all", "anchors need the film/mlp design on all 752 genes"
        # with --cond-pcs > 0 the knockdown is applied before the projection (plan entry 81): only its component inside the training systems' span reaches the condition network
        az = np.load(R2 / args.anchor_dir / "anchors.npz"); kx = pd.read_csv(R2 / args.anchor_dir / "experiments.tsv", sep="\t")
        gname = {g: i for i, g in enumerate(e["rbp_names"])}; exp_r = np.array([gname[r] for r in kx.rbp])
        if args.unit == "system":
            MATCH = {"HepG2": "endoderm", "K562": "blood", "hNSC": "neural progenitor"}; exp_units = [np.array([SYS.index(MATCH[c])]) for c in kx.cell]
        else:
            exp_units = [np.array([int(c) for c in str(v).split(",")]) for v in kx.cells]
        keep_exp = np.array([bool(trs[u].all()) for u in exp_units])
        excluded_exp = []
        if args.anchor_exclude_frac > 0:  # plan entry 80: held-out experiments (ENCODE only; the single NOVA2 experiment stays in)
            cand = np.flatnonzero(kx.source.str.startswith("ENCODE").values); ex_rng = np.random.default_rng(args.anchor_exclude_seed)
            excluded_exp = sorted(ex_rng.choice(cand, int(round(args.anchor_exclude_frac * len(cand))), replace=False).tolist()); keep_exp[excluded_exp] = False
        exp_dz = np.array([float(np.mean([(np.log1p(kx.rho[k] * np.expm1(lc[u, exp_r[k]])) - lc[u, exp_r[k]]) / sd_c[exp_r[k]] for u in exp_units[k]])) for k in range(len(kx))], np.float32)
        a_exp, a_site, a_obs, a_sig = az["exp"], az["site"], az["dlogit"].astype(np.float32), az["significant"]
        a_fit = np.nonzero(fit[a_site] & keep_exp[a_exp])[0]; a_fit_sig = a_fit[a_sig[a_fit]]
        exp_fit_sig = [a_fit_sig[a_exp[a_fit_sig] == k] for k in range(len(kx))]; exp_fit_all = [a_fit[a_exp[a_fit] == k] for k in range(len(kx))]
        exp_ok = np.array([len(x) >= 20 for x in exp_fit_sig]) & keep_exp; exp_p = np.sqrt(np.array([len(x) for x in exp_fit_sig], float) * exp_ok); exp_p /= exp_p.sum()
        pair_e = np.concatenate([[k] * len(u) for k, u in enumerate(exp_units)]); pair_u = np.concatenate(exp_units)
        print(f"anchors: {len(a_fit)} training ({len(a_fit_sig)} significant) in {int(exp_ok.sum())} usable experiments; knockdown size median {np.median(exp_dz[exp_ok]):.2f} SD", flush=True)

        def g_of(Xc):
            gamma, beta = model.cond(Xc).chunk(2, -1)
            return torch.cat([gamma * model.w.weight[0], (beta * model.w.weight[0]).sum(-1, keepdim=True)], -1)

        def delta_g():
            Xb = X[T(pair_u)]; Xk = Xb.clone()
            if proj is None or args.cond_span == "anchored":  # anchored span: e_r is in the span, P e_r = e_r, so the knockdown is added directly (bit-identical to the unprojected loss)
                Xk[torch.arange(len(pair_u), device=dev), T(exp_r[pair_e])] += T(exp_dz[pair_e])
            else:
                Xk = Xk + T(exp_dz[pair_e])[:, None] * T(proj)[T(exp_r[pair_e])]  # perturb, then project: dz x (row r of the projection)
            d = g_of(Xk) - g_of(Xb); out = torch.zeros(len(kx), d.shape[1], device=dev).index_add_(0, T(pair_e), d)
            return out / T(np.bincount(pair_e, minlength=len(kx)).astype(np.float32))[:, None]

        def anchor_loss():
            ks = rng.choice(len(kx), args.anchor_E, replace=False, p=exp_p); m_ = args.anchor_m
            b = np.concatenate([np.concatenate([rng.choice(exp_fit_sig[k], m_), rng.choice(exp_fit_all[k], m_)]) for k in ks])
            h = model.site(T(F[a_site[b]])); H = torch.cat([h, torch.ones_like(h[:, :1])], 1)
            pred = (H * delta_g()[T(a_exp[b])]).sum(1).reshape(args.anchor_E, 2 * m_); obs = T(a_obs[b]).reshape(args.anchor_E, 2 * m_)
            pc = pred - pred.mean(1, keepdim=True); oc = obs - obs.mean(1, keepdim=True)
            r = (pc * oc).sum(1) / (pc.norm(dim=1) * oc.norm(dim=1)).clamp_min(1e-8)
            return (1 - r).mean()
    span_info = None
    if args.cond_span == "anchored":  # plan supplement 2026-10-16: training-system span plus the anchored genes' directions (identity on everything the loss sees)
        assert args.anchors > 0 and args.cond_pcs == 0 and args.cond != "kernel" and args.mix_n == 0 and args.cond_noise <= 0 and args.design == "film"
        span_genes = np.unique(exp_r[exp_ok]); G_ = Z.shape[1]
        Ztr = Z[trs].astype(np.float64); Ztr -= Ztr.mean(0)  # re-centred in float64: float32 rounding would otherwise leave a spurious 15th direction
        B = np.concatenate([Ztr, np.eye(G_)[span_genes]], 0)  # rows: centred training vectors, then unit vectors
        sv, Vt = np.linalg.svd(B, full_matrices=False)[1:]; rank = int((sv > sv[0] * 1e-6).sum()); V = Vt[:rank].T  # [G, rank]
        assert rank <= int(trs.sum()) - 1 + len(span_genes), (rank, sv[-3:])
        proj = (V @ V.T).astype(np.float32)
        err_sys = float(np.abs(Z[trs] @ proj - Z[trs]).max()); err_gene = float(np.abs(proj[span_genes] - np.eye(G_, dtype=np.float32)[span_genes]).max())
        assert err_sys < 1e-4 and err_gene < 1e-4, (err_sys, err_gene)
        # training units are left untouched (P x = x exactly, so the run is bit-identical to the unprojected one); only held-out units are projected
        Zp = (Z @ proj).astype(np.float32); Z = np.where(trs[:, None], Z, Zp).astype(np.float32)
        Zsys = Z if args.unit == "system" else np.where(trs_sys[:, None], Zsys, (Zsys @ proj).astype(np.float32)).astype(np.float32)
        span_info = dict(rank=rank, n_training_units=int(trs.sum()), n_anchored_genes=int(len(span_genes)), max_dev_training_systems=err_sys, max_dev_anchored_genes=err_gene)
        print(f"cond-span anchored: rank {rank} = {int(trs.sum()) - 1} system directions + {len(span_genes)} anchored genes (overlap removed); max |Px - x| training systems {err_sys:.1e}, anchored genes {err_gene:.1e}", flush=True)
    cwd = args.wd if args.cond_wd < 0 else args.cond_wd
    is_cond = lambda n_: n_.startswith("cond.") or ".cond." in n_  # noqa: E731
    groups = [{"params": [p for n_, p in model.named_parameters() if not is_cond(n_)], "weight_decay": args.wd},
              {"params": [p for n_, p in model.named_parameters() if is_cond(n_)], "weight_decay": cwd}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.lr)
    X = T(Z); Xsys = T(Zsys); Xtr = T(Z[trs]); cm = T(trs.astype(np.float32))
    tr_cols = np.nonzero(trs)[0]
    print(f"fold {args.fold}, seed {args.seed}: fit sites {len(fit_idx)}, validation sites {len(val_idx)}, held-out sites {len(ev_idx)}, inputs {F.shape[1]}", flush=True)

    def predict(idx, Xc=None):
        Xc = X if Xc is None else Xc
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 8192):
                out.append(fwd(T(F[idx[s:s + 8192]]), Xc, idx[s:s + 8192]).cpu().numpy())
        model.train()
        return np.concatenate(out) if out else np.zeros((0, Xc.shape[0]), np.float32)

    def val_score():
        Dv = predict(val_idx)
        if args.select == "ll":
            return ll_gain(Rc[val_idx], Nc[val_idx], Dv, offset[val_idx], trs, trs)
        return corr_metric(R[val_idx], N[val_idx], Dv, offset[val_idx], trs, trs, 50)["corr"] or -1

    w_fit = np.where(EX[fit_idx, 0] > 0, args.oversample, 1.0)
    if args.alt_frac >= 0:  # constitutive or unused sites in training: fix the share of alternative sites per batch
        a_ = alt[fit_idx]; w_fit = w_fit * np.where(a_, args.alt_frac / max(a_.sum(), 1), (1 - args.alt_frac) / max((~a_).sum(), 1))
    if args.switch_frac >= 0:  # sites that switch between training systems (definition uses training systems only)
        cv = (N[fit_idx] >= args.switch_min_reads) & trs[None]; u_ = np.where(cv, R[fit_idx] / np.maximum(N[fit_idx], 1), np.nan)
        with np.errstate(all="ignore"):
            sw = (cv.sum(1) >= 2) & (np.nanmax(u_, 1) - np.nanmin(u_, 1) >= args.switch_range)
        w_fit = w_fit * np.where(sw, args.switch_frac / max(sw.sum(), 1), (1 - args.switch_frac) / max((~sw).sum(), 1))
        print(f"switching fit sites: {int(sw.sum())} of {len(fit_idx)}", flush=True)
    w_fit = w_fit / w_fit.sum()
    if args.rank_loss > 0:
        U_raw = (R / np.maximum(N, 1)).astype(np.float32)
    if args.mix_n > 0 or args.cond_noise > 0:  # plan entry 74: augmentation of the condition space (training units only)
        assert args.design != "group", "mixtures and noise are implemented for the film design only"
        cpm_tr = np.expm1(lc[trs].astype(np.float64)); tr_units = np.nonzero(trs)[0]
        mu_c64, sd_c64 = mu_c.astype(np.float64), sd_c.astype(np.float64)
        P64 = None if proj is None else proj.astype(np.float64)

        def mixtures():
            a = rng.choice(len(tr_units), args.mix_n); b = (a + rng.integers(1, len(tr_units), args.mix_n)) % len(tr_units)
            lam = rng.beta(args.mix_alpha, args.mix_alpha, args.mix_n)
            Zm = (np.log1p(lam[:, None] * cpm_tr[a] + (1 - lam[:, None]) * cpm_tr[b]) - mu_c64) / sd_c64
            if P64 is not None:
                Zm = Zm @ P64
            return tr_units[a], tr_units[b], lam.astype(np.float32), Zm.astype(np.float32)

        def noisy(Zt):
            Zn = Zt + args.cond_noise * np.random.default_rng(rng.integers(1 << 31)).standard_normal(Zt.shape).astype(np.float32)
            return Zn if proj is None else (Zn @ proj).astype(np.float32)
    best, bad, state, best_step, step, hist = -np.inf, 0, None, 0, 0, []
    model.train()
    while step < args.max_steps:
        idx = rng.choice(fit_idx, args.batch, p=w_fit) if (args.oversample != 1.0 or args.alt_frac >= 0 or args.switch_frac >= 0) else rng.choice(fit_idx, args.batch)
        if args.mix_n > 0 or args.cond_noise > 0:
            Ztr = Z[trs] if args.cond_noise <= 0 else noisy(Z[trs])
            if args.mix_n > 0:
                ma, mb, lam, Zm = mixtures(); Xstep = T(np.concatenate([Ztr, Zm]))
            else:
                Xstep = T(Ztr)
            Dall = fwd(T(F[idx]), Xstep, idx); D = Dall[:, :int(trs.sum())]
        else:
            D = fwd(T(F[idx]), X, idx)[:, T(tr_cols)]
        r, n_ = T(Rc[idx][:, trs]), T(Nc[idx][:, trs])
        cen = (D * n_).sum(1, keepdim=True) / n_.sum(1, keepdim=True).clamp_min(1e-6)
        Dc = D - cen
        eta = T(offset[idx])[:, None] + Dc
        loss = -(r * nn.functional.logsigmoid(eta) + (n_ - r) * nn.functional.logsigmoid(-eta)).sum() / n_.sum().clamp_min(1)
        if args.mix_n > 0:  # mixtures: reads mixed with the same weight as the expression, capped like the real pairs
            l_ = T(lam)[None]; Rm = l_ * T(R[idx][:, ma]) + (1 - l_) * T(R[idx][:, mb]); Nm = l_ * T(N[idx][:, ma]) + (1 - l_) * T(N[idx][:, mb])
            sc_ = torch.clamp(args.cap / Nm.clamp_min(1), max=1.0); Rm, Nm = Rm * sc_, Nm * sc_
            etam = T(offset[idx])[:, None] + Dall[:, int(trs.sum()):] - cen
            loss = loss + args.mix_w * -(Rm * nn.functional.logsigmoid(etam) + (Nm - Rm) * nn.functional.logsigmoid(-etam)).sum() / Nm.sum().clamp_min(1)
        if args.aux_level > 0:  # auxiliary target: pooled reads of the training systems, logit from the site network
            zl = model.lev(model.site(T(F[idx])))[:, 0]; rp, np_ = r.sum(1), n_.sum(1)
            loss = loss + args.aux_level * -(rp * nn.functional.logsigmoid(zl) + (np_ - rp) * nn.functional.logsigmoid(-zl)).sum() / np_.sum().clamp_min(1)
        if args.rank_loss > 0:  # pairs (a, b) with observed u_a - u_b >= rank_diff, both systems well covered
            u_, ok = T(U_raw[idx][:, trs]), T(N[idx][:, trs]) >= args.rank_min_reads
            du = u_[:, :, None] - u_[:, None, :]; m = ok[:, :, None] & ok[:, None, :] & (du >= args.rank_diff)
            if m.any():
                loss = loss + args.rank_loss * (torch.relu(-(D[:, :, None] - D[:, None, :])) * du)[m].mean()
        if args.anchors > 0:
            loss = loss + args.anchors * anchor_loss()
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % args.eval_every == 0:
            v = val_score(); hist.append((step, round(v, 5)))
            if v > best + 1e-6:
                best, bad, best_step = v, 0, step; state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
    model.load_state_dict(state)
    De = predict(ev_idx)
    res = dict(trainer="sys_train", config=vars(args), fit_sites=int(len(fit_idx)), best_step=best_step, steps_run=step,
               validation_best=best, history=hist)
    if args.anchors > 0:
        res["anchor_excluded_experiments"] = [int(k) for k in excluded_exp]; res["anchor_usable_experiments"] = int(exp_ok.sum())
    if span_info is not None:
        res["cond_span"] = span_info
    minor = pooled[ev_idx] < 0.2
    for MIN in (150, 50):
        res[f"all_min{MIN}"] = corr_metric(R[ev_idx], N[ev_idx], De, offset[ev_idx], trs, trs, MIN)
        res[f"minor_min{MIN}"] = corr_metric(R[ev_idx], N[ev_idx], De, offset[ev_idx], trs, trs, MIN, rows=minor)
        if HO:
            res[f"held_out_system_min{MIN}"] = corr_metric(R[ev_idx], N[ev_idx], De, offset[ev_idx], trs, ~trs, MIN)
    ev_alt = ev_idx[alt[ev_idx] & has[ev_idx]]; Da = predict(ev_alt)
    res["ll_gain_training_systems"] = ll_gain(R[ev_alt], N[ev_alt], Da, offset[ev_alt], trs, trs)
    if HO:
        res["ll_gain_held_out_system"] = ll_gain(R[ev_alt], N[ev_alt], Da, offset[ev_alt], trs, ~trs)
    if args.unit != "system":  # the saved predictions are the systems', from the systems' expression
        De = predict(ev_idx, Xsys); res["unit_metrics"] = {k: res.pop(k) for k in list(res) if k.startswith(("all_min", "minor_min", "held_out_system_min", "ll_gain"))}
        ps = (Rsys * trs_sys).sum(1) / np.maximum((Nsys * trs_sys).sum(1), 1); off_s = np.log(np.clip(ps, EPS, 1 - EPS) / (1 - np.clip(ps, EPS, 1 - EPS)))
        for MIN in (150, 50):
            res[f"all_min{MIN}"] = corr_metric(Rsys[ev_idx], Nsys[ev_idx], De, off_s[ev_idx], trs_sys, trs_sys, MIN)
            if HO:
                res[f"held_out_system_min{MIN}"] = corr_metric(Rsys[ev_idx], Nsys[ev_idx], De, off_s[ev_idx], trs_sys, ~trs_sys, MIN)
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    name = (f"{args.design}_{args.cond}_fold{args.fold}_seed{args.seed}" + (f"_ho{args.holdout_system.replace(' ', '')}" if args.holdout_system else f"_hog{args.holdout_group.replace(' ', '')}" if args.holdout_group else "") + args.tag)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    np.save(OUT / f"{name}_pred.npy", De.astype(np.float16)); np.save(OUT / f"{name}_idx.npy", ev_idx)
    if args.save_all:
        np.save(OUT / f"{name}_predall.npy", predict(np.arange(len(sites))).astype(np.float16))
    torch.save({"state": {k: v for k, v in state.items() if not k.startswith("lev.")}, "mu": mu, "sd": sd, "mu_c": mu_c, "sd_c": sd_c, "proj": proj, "train_systems": trs_sys, "train_units": trs, "config": vars(args)}, OUT / f"{name}.pt")
    np.save(OUT / f"{name}_extra.npy", EX[ev_idx]) if args.design == "group" else None
    print(json.dumps({k: v for k, v in res.items() if k not in ("history", "config")}), flush=True)


if __name__ == "__main__":
    main()
