#!/usr/bin/env python3
"""Verifier extension: the canonical-donor variant effect (donor loss, the larger predicted effect and the likely
'selected delta score' of the manuscript) at MAP2 chr2:209,696,351 G>T.

1. NOVA1 attribution of the canonical-donor loss on the logit deviation scale, D_ref - D_alt at 209,696,350, over the
   8 neuron training cell types, 20 fold-0 seeds (gradient; gradient x NOVA1 system z; rank; sign per seed;
   half-ensemble Spearman); RBPs ranked by gradient alone too.
2. Is that attribution grounded in NOVA motifs? Knock out NOVA motifs on BOTH alleles and compare the change of the
   NOVA1 loss-gradient with 50 random and 50 position-matched controls (same positions mutated on both alleles):
     YCAY -> YGAY (all 18), and an iterated NOVA1-PWM knockout that repeats until no NOVA1 PWM hit is left outside
     +-10 nt (the explain script's single pass leaves hits).
Output: R2/explain/verify/verify_motif_grounding_map2_canonical.json
"""
import json, re, sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, FOLDS, R2  # noqa: E402
from round2_trunk import TrunkFeatures, WIN  # noqa: E402
from verify_motif_grounding_map2_model import fetch, read_pwms, scan, VPOS, DON  # noqa: E402

dev = "cuda:1"


def main():
    rng = np.random.default_rng(777)
    sites, ct, R, N, Rc, Nc, F, X_np, sys_idx, n_sys = load()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"]); nr = len(names)
    conds = list(e["conditions"]); zsys = e["z"][conds.index("system:neuron")].astype(np.float64)
    tr = ~ct.held_out.values; neu_i = np.nonzero(tr & (ct.system.values == "neuron"))[0]
    nova = names.index("NOVA1")
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    ref = fetch("chr2", DON - WIN, DON + WIN); vi = VPOS - DON + WIN; assert ref[vi] == 2
    alt = ref.copy(); alt[vi] = 3
    core = ref[WIN - 400:WIN + 401].copy()

    def full(c, allele):
        w = np.concatenate([ref[:WIN - 400], c, ref[WIN + 401:]]).copy()
        if allele == "alt":
            w[vi] = 3
        return w

    # per-seed neuron-mean condition Jacobians (own jacrev)
    models, JN = [], []
    for seed in range(1, 21):
        m = Deviation("film", 384, X_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
        m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
        wv = m.w.weight[0].detach()
        def g(x):
            gm, bt = m.cond(x).chunk(2, -1)
            return torch.cat([gm * wv, (bt * wv).sum(-1, keepdim=True)], -1)
        J = torch.func.vmap(torch.func.jacrev(g))(torch.as_tensor(X_np[neu_i], device=dev)).detach().double().cpu().numpy()  # [8, 33, 712]
        JN.append(J); models.append(m)

    def grads(wins):
        with torch.no_grad():
            fw = torch.cat([trunk(torch.as_tensor(np.stack(wins[s:s + 25]), device=dev)).float() for s in range(0, len(wins), 25)])
        out = []
        for m, J in zip(models, JN):
            with torch.no_grad():
                h = m.site(fw).double().cpu().numpy()
            H = np.concatenate([h, np.ones((len(h), 1))], 1)
            gc = np.einsum("wk,ckr->wcr", H, J)  # [w, 8, 712]
            out.append(gc[..., :nr] + gc[..., nr:])
        return np.stack(out)  # [20, w, 8, 356]

    res = {}
    G = grads([full(core, "ref"), full(core, "alt")])
    loss = G[:, 0] - G[:, 1]                     # gradient of D_ref - D_alt per neuron cell type [20, 8, 356]
    lg = loss.mean(1)                            # [20, 356]
    gx = lg * zsys[None]
    rk = lambda v, i: int((v > v[i]).sum() + 1)  # noqa: E731
    xin = (X_np[:, :nr] + X_np[:, nr:])[neu_i]
    mode = ((loss > 0) & (xin[None] > 0)).mean(1) - ((loss < 0) & (xin[None] < 0)).mean(1)
    res["loss_attribution"] = dict(
        nova1_grad_positive_seeds=int((lg[:, nova] > 0).sum()), nova1_rank_grad_ensemble=rk(lg.mean(0), nova),
        nova1_rank_gradxinput_ensemble=rk(gx.mean(0), nova), nova1_rank_gradxinput_per_seed=[rk(x, nova) for x in gx],
        nova1_rank_gradxinput_half1=rk(gx[:10].mean(0), nova), nova1_rank_gradxinput_half2=rk(gx[10:].mean(0), nova),
        half_spearman_gradxinput=float(spearmanr(gx[:10].mean(0), gx[10:].mean(0))[0]),
        half_spearman_grad=float(spearmanr(lg[:10].mean(0), lg[10:].mean(0))[0]),
        top15_gradxinput=[(names[i], round(float(gx.mean(0)[i]), 6)) for i in np.argsort(-gx.mean(0))[:15]],
        top15_grad=[(names[i], round(float(lg.mean(0)[i]), 6)) for i in np.argsort(-lg.mean(0))[:15]],
        nova1_mode_score_mean=float(mode[:, nova].mean()),
        nova1_ref_grad=float(G[:, 0].mean(1)[:, nova].mean()), nova1_alt_grad=float(G[:, 1].mean(1)[:, nova].mean()),
        nova1_neuron_system_z=float(zsys[nova]),
        rank_of_nova1_z_among_rbps_in_neuron_system=rk(zsys, nova))
    print(json.dumps(res["loss_attribution"], indent=1), flush=True)

    # knockouts on both alleles
    pw, bgv, own = read_pwms(); ids = own["NOVA1"]
    s = "".join("ACGTN"[x] for x in core)
    ycay = [mm.start() for mm in re.finditer(r"(?=[CT]CA[CT])", s)]
    ypos = {i + 1: 2 for i in ycay if abs(i + 1 - 400) > 10}
    # iterated PWM knockout
    ko = core.copy(); kpos = {}
    for it in range(10):
        hs = [(i, pm, b) for i, pm, b, _ in scan(ko, ids, pw, bgv) if abs(pm - 400) > 10]
        if not hs:
            break
        for i, pm, b in hs:
            # choose the base that minimises the max NOVA1 PWM hit over windows covering pm: try all 3 alternatives
            best, bestn = None, 1e9
            for nb in range(4):
                if nb == core[pm]:
                    continue
                t = ko.copy(); t[pm] = nb
                n = sum(1 for i2, pm2, _, w2 in scan(t[max(pm - 12, 0):pm + 13], ids, pw, bgv))
                if n < bestn:
                    best, bestn = nb, n
            ko[pm] = best; kpos[pm] = best
    left = [(i - 400) for i, pm, _, _ in scan(ko, ids, pw, bgv) if abs(pm - 400) > 10]
    res["iterated_pwm_ko"] = dict(positions_mutated=len(kpos), hits_left_outside_10nt=len(left), left=left,
                                  hits_left_within_10nt=len(scan(ko, ids, pw, bgv)) - len(left))
    print(res["iterated_pwm_ko"], flush=True)
    yko = core.copy()
    for p, b in ypos.items():
        yko[p] = b
    allowed = np.array([i for i in range(801) if abs(i - 400) > 10])
    for tname, kw, kp in (("YCAY", yko, sorted(ypos)), ("NOVA1_PWM_iterated", ko, sorted(kpos))):
        ctr_r, ctr_n = [], []
        free = np.setdiff1d(allowed, kp)
        for _ in range(50):
            c = core.copy()
            for p in rng.choice(free, len(kp), replace=False):
                c[p] = rng.choice([x for x in range(4) if x != c[p]])
            ctr_r.append(c)
            c = core.copy(); used = set(kp)
            for p in kp:
                cand = [q for q in range(p - 10, p + 11) if 0 <= q <= 800 and abs(q - 400) > 10 and q not in used]
                q = int(rng.choice(cand)); used.add(q); c[q] = rng.choice([x for x in range(4) if x != c[q]])
            ctr_n.append(c)
        cores = [core, kw] + ctr_r + ctr_n
        Gr = grads([full(c, "ref") for c in cores]); Ga = grads([full(c, "alt") for c in cores])
        L = (Gr - Ga).mean(2)          # [20, w, 356] loss-gradient
        Rf = Gr.mean(2)                # reference-allele gradient
        out = {}
        for lab, A in (("loss_gradient", L), ("ref_gradient", Rf)):
            ens = A.mean(0); d = ens - ens[0]
            dk, dr, dn = d[1], d[2:52], d[52:]
            zr = (dk - dr.mean(0)) / dr.std(0); zn = (dk - dn.mean(0)) / dn.std(0)
            ps = A - A[:, :1]
            zs = (ps[:, 1] - ps[:, 2:52].mean(1)) / ps[:, 2:52].std(1)
            out[lab] = dict(nova1_base=float(ens[0, nova]), nova1_ko_change=float(dk[nova]), z_random=float(zr[nova]), z_nearby=float(zn[nova]),
                            rank_abs_z_random=int((np.abs(zr) > abs(zr[nova])).sum() + 1), rank_abs_z_nearby=int((np.abs(zn) > abs(zn[nova])).sum() + 1),
                            seeds_z_gt2=int((zs[:, nova] > 2).sum()), seeds_z_lt_m2=int((zs[:, nova] < -2).sum()),
                            nova1_rank_gradxinput_after_ko=rk(ens[1] * zsys, nova) if lab == "loss_gradient" else None,
                            share_of_nova1_signal_removed=float(-dk[nova] / ens[0, nova]))
        res[f"ko_{tname}"] = dict(n_mutated=len(kp), **out)
        print(tname, json.dumps(res[f"ko_{tname}"]), flush=True)
    json.dump(res, open(R2 / "explain/verify/verify_motif_grounding_map2_canonical.json", "w"), indent=1)


if __name__ == "__main__":
    main()
