#!/usr/bin/env python3
"""Verifier for explain_motif_map2.py (independent code paths).

1. Windows built from the FASTA index directly (not round2_trunk.Genome); features from the frozen trunk.
2. Gradients over the condition matrix by plain autograd through Deviation.forward (not attrib_lib), 20 fold-0 seeds:
   canonical donor (ref), cryptic donor (alt), variant effect at the cryptic donor (alt - ref), and two quantities the
   explain script did not score: the variant effect at the canonical donor (the predicted donor loss), and usage-scale
   delta scores (sigmoid(average part + centred deviation), average part refit as in case_map2.py).
3. NOVA1 knockout re-check with an independent PWM scanner: are all NOVA1 hits destroyed, and z of the NOVA1 gradient
   change against 50 random and 50 position-matched controls (different RNG from the explain script).
4. Sequence saliency of each RBP's neuron gradient at the canonical donor (first-order, trunk Jacobian x site-net
   Jacobian x condition Jacobian): is NOVA1's gradient more sensitive at YCAY / NOVA1-PWM positions than other RBPs'
   gradients are? Ratio of mean |in-silico mutation effect| at motif positions vs other positions, ranked over 356 RBPs.
Output: R2/explain/verify/verify_motif_grounding_map2_model.json
"""
import json, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_train import load, Deviation, logit_u, FOLDS, R2, MIN_MEAN  # noqa: E402
from round2_trunk import TrunkFeatures, WIN, HALF_CTX, FEAT_W  # noqa: E402
from ecasp.train_base.model import ResidualUnit  # noqa: E402

dev = "cuda:1"
FA = "/home1/xyf/data/openspliceai_data/fasta/genome.fa"
VPOS, DON, CRY = 209696351, 209696350, 209696349
CAT = Path("/home2/xyf/project/Fabric_Alphagenome/data/processed/rbp_motif_catalog")
OUTF = R2 / "explain/verify/verify_motif_grounding_map2_model.json"


def fetch(chrom, start, end):
    for l in open(FA + ".fai"):
        n, ln, off, lb, lby = l.split("\t")[:5]
        if n == chrom:
            off, lb, lby = int(off), int(lb), int(lby); break
    s0, e0 = start - 1, end
    a = off + (s0 // lb) * lby + s0 % lb; b = off + ((e0 - 1) // lb) * lby + (e0 - 1) % lb
    with open(FA, "rb") as f:
        f.seek(a); raw = f.read(b - a + 1).decode().replace("\n", "").upper()
    assert len(raw) == end - start + 1
    return np.array(["ACGT".find(x) if x in "ACGT" else 4 for x in raw], np.uint8)


def win(site, alt):
    w = fetch("chr2", site - WIN, site + WIN)
    if alt:
        assert w[VPOS - site + WIN] == 2  # G
        w = w.copy(); w[VPOS - site + WIN] = 3  # T
    return w


def read_pwms():
    pw, cur, name = {}, None, None
    for line in open(CAT / "rbp_motifs.meme"):
        t = line.split()
        if line.startswith("MOTIF"):
            if name and cur:
                pw[name] = np.array(cur)
            name, cur = t[1], []
        elif name is not None and len(t) == 4:
            try:
                cur.append([float(x) for x in t])
            except ValueError:
                pass
    if name and cur:
        pw[name] = np.array(cur)
    bg = json.load(open(CAT / "background.json"))["probabilities"]; bgv = np.array([bg[x] for x in "ACGT"])
    mc = pd.read_csv(CAT / "motif_catalog.tsv", sep="\t")
    own = {}
    for _, r in mc.iterrows():
        if len(set(str(r.argmax_ppm_sequence_audit_only))) <= 1:
            continue
        for g in json.loads(r.factor_gene_names):
            own.setdefault(g, []).append(r.canonical_pwm_id)
    return pw, bgv, own


def scan(seq, pwm_ids, pw, bgv):
    """hits (start, key position, least likely base) of any PWM: score >= min + 0.85 (max - min) of log-odds."""
    res = []
    for p in pwm_ids:
        m = np.clip(pw[p], 1e-4, 1); lod = np.log(m / bgv); w = len(m)
        thr = lod.min(1).sum() + 0.85 * (lod.max(1).sum() - lod.min(1).sum())
        for i in range(len(seq) - w + 1):
            s = seq[i:i + w]
            if (s > 3).any():
                continue
            if lod[np.arange(w), s].sum() >= thr:
                j = int(np.argmax(m.max(1))); res.append((i, i + j, int(np.argmin(m[j])), w))
    return res


def main():
    torch.manual_seed(0); rng = np.random.default_rng(12345)
    sites, ct, R, N, Rc, Nc, F, X_np, sys_idx, n_sys = load()
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); names = list(e["rbp_names"]); nr = len(names)
    conds = list(e["conditions"]); zsys = e["z"][conds.index("system:neuron")].astype(np.float64)
    tr = ~ct.held_out.values; neu = tr & (ct.system.values == "neuron"); neu_i = np.nonzero(neu)[0]
    nova = names.index("NOVA1")
    fit = (sites.split.values == "train") & ~np.isin(sites.chrom.values, FOLDS[0])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    row = int(np.nonzero((sites.chrom.values == "chr2") & (sites.pos.values == DON))[0][0])
    trunk = TrunkFeatures(0, mu.astype(np.float32), sd.astype(np.float32)).to(dev).eval()
    W = {"can_ref": win(DON, False), "can_alt": win(DON, True), "cry_ref": win(CRY, False), "cry_alt": win(CRY, True)}
    keys = list(W)
    with torch.no_grad():
        f4 = trunk(torch.as_tensor(np.stack([W[k] for k in keys]), device=dev)).float()
    out = {"feature_vs_stored_maxabs": float(np.abs(f4[0].cpu().numpy() - (F[row] - mu) / sd).max())}

    # average part (as case_map2.py) for the usage scale
    L = logit_u(R, N); covm = (N >= MIN_MEAN) & tr[None]
    offset = np.nanmean(np.where(covm, L, np.nan), 1); use = fit & (covm.sum(1) >= 2)
    Xa = torch.as_tensor(((F[use] - mu) / sd).astype(np.float32), device=dev); ya = torch.as_tensor(offset[use].astype(np.float32), device=dev)
    avg = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(avg.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(30):
        perm = torch.randperm(len(ya), device=dev)
        for s in range(0, len(ya), 1024):
            b = perm[s:s + 1024]; loss = ((avg(Xa[b])[:, 0] - ya[b]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    avg.eval()
    with torch.no_grad():
        a4 = avg(f4)[:, 0]
    out["average_part_logit"] = dict(zip(keys, a4.cpu().numpy().round(3).tolist()))
    out["observed_offset_canonical"] = float(offset[row])

    trt = torch.as_tensor(tr, device=dev); xin = X_np[:, :nr] + X_np[:, nr:]
    Q = ["can_ref", "cry_alt", "var_cry_logit", "var_can_logit", "var_cry_usage", "var_can_usage"]
    G = {q: [] for q in Q}; MODE = {q: [] for q in Q}; GCT = {q: [] for q in Q}; usage = []
    Jn_seeds, hjac_seeds = [], []
    for seed in range(1, 21):
        m = Deviation("film", 384, X_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
        m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
        X = torch.tensor(X_np, device=dev, requires_grad=True)
        D = m(f4, X)  # [4, 145]
        Dc = D - D[:, trt].mean(1, keepdim=True)
        U = torch.sigmoid(a4[:, None] + Dc)
        usage.append(U.detach().cpu().numpy())
        k = {kk: i for i, kk in enumerate(keys)}
        nt = torch.as_tensor(neu_i, device=dev)
        qs = {"can_ref": D[k["can_ref"], nt].sum(), "cry_alt": D[k["cry_alt"], nt].sum(),
              "var_cry_logit": (D[k["cry_alt"], nt] - D[k["cry_ref"], nt]).sum(), "var_can_logit": (D[k["can_alt"], nt] - D[k["can_ref"], nt]).sum(),
              "var_cry_usage": (U[k["cry_alt"], nt] - U[k["cry_ref"], nt]).sum(), "var_can_usage": (U[k["can_alt"], nt] - U[k["can_ref"], nt]).sum()}
        for q, val in qs.items():
            gr = torch.autograd.grad(val, X, retain_graph=True)[0].detach().double().cpu().numpy()[neu_i]  # [8, 712]
            gsum = gr[:, :nr] + gr[:, nr:]
            G[q].append(gsum.mean(0)); GCT[q].append(gr[:, nr:].mean(0))
            MODE[q].append(((gsum > 0) & (xin[neu_i] > 0)).mean(0) - ((gsum < 0) & (xin[neu_i] < 0)).mean(0))
        # condition Jacobian of the 32 h-coefficients (w_k dgamma_k/dx), my own jacrev, neuron mean
        wv = m.w.weight[0].detach()
        def gam(x):
            return m.cond(x).chunk(2, -1)[0] * wv
        Jg = torch.func.vmap(torch.func.jacrev(gam))(torch.as_tensor(X_np[neu_i], device=dev)).mean(0).detach().double().cpu().numpy()  # [32, 712]
        def bet(x):
            return (m.cond(x).chunk(2, -1)[1] * wv).sum(-1)
        Jb = torch.func.vmap(torch.func.jacrev(bet))(torch.as_tensor(X_np[neu_i], device=dev)).mean(0).detach().double().cpu().numpy()  # [712]
        Jn_seeds.append((Jg, Jb))
        # check: gradient of can_ref from J equals autograd (with 1 - 0 centring: plain D, no centring)
        with torch.no_grad():
            h = m.site(f4).double().cpu().numpy()
        gJ = h[0] @ Jg + Jb; gJ = gJ[:nr] + gJ[nr:]
        if seed == 1:
            out["check_closed_vs_autograd_can_ref"] = float(np.abs(gJ - G["can_ref"][-1]).max()); out["scale_can_ref_grad"] = float(np.abs(G["can_ref"][-1]).max())
        # site-net Jacobian dh/df at the canonical reference features
        hjac_seeds.append(torch.autograd.functional.jacobian(lambda f: m.site(f[None])[0], f4[0]).detach().double().cpu().numpy())  # [32, 384]
        del m; torch.cuda.empty_cache()
    U = np.mean(usage, 0)
    out["predicted_usage_neuron_mean"] = {kk: float(U[i, neu_i].mean()) for i, kk in enumerate(keys)}

    def rank_desc(v, i):
        return int((v > v[i]).sum() + 1)
    summ = {}
    for q in Q:
        A = np.stack(G[q]); Act = np.stack(GCT[q]); Md = np.stack(MODE[q]); gx = A * zsys[None]
        summ[q] = dict(nova1_positive_seeds=int((A[:, nova] > 0).sum()), nova1_rank_desc_grad_ensemble=rank_desc(A.mean(0), nova),
                       nova1_rank_asc_grad_ensemble=rank_desc(-A.mean(0), nova), nova1_rank_abs_grad_ensemble=rank_desc(np.abs(A.mean(0)), nova),
                       nova1_rank_desc_gradxinput_ensemble=rank_desc(gx.mean(0), nova), nova1_rank_asc_gradxinput_ensemble=rank_desc(-gx.mean(0), nova),
                       nova1_rank_desc_gradxinput_per_seed=[rank_desc(x, nova) for x in gx],
                       nova1_ct_entry_positive_seeds=int((Act[:, nova] > 0).sum()),
                       nova1_mode_mean=float(Md[:, nova].mean()),
                       half_spearman_grad=float(spearmanr(A[:10].mean(0), A[10:].mean(0))[0]),
                       half_spearman_gradxinput=float(spearmanr(gx[:10].mean(0), gx[10:].mean(0))[0]),
                       top10_gradxinput=[names[i] for i in np.argsort(-gx.mean(0))[:10]],
                       bottom10_gradxinput=[names[i] for i in np.argsort(gx.mean(0))[:10]],
                       nova1_grad_ensemble=float(A[:, nova].mean()), median_abs_grad_ensemble=float(np.median(np.abs(A.mean(0)))))
        print(q, {kk: v for kk, v in summ[q].items() if "per_seed" not in kk}, flush=True)
    out["gradients"] = summ

    # ---- 3. NOVA1 knockout re-check
    pw, bgv, own = read_pwms()
    nova_ids = own["NOVA1"]
    core = W["can_ref"][WIN - 400:WIN + 401]
    h0 = scan(core, nova_ids, pw, bgv)
    pos = {}
    for i, pm, base, _ in h0:
        if abs(pm - 400) > 10 and core[pm] != base:
            pos[pm] = base
    ko = core.copy()
    for pm, base in pos.items():
        ko[pm] = base
    h1 = scan(ko, nova_ids, pw, bgv)
    out["nova1_ko"] = dict(n_pwms=len(nova_ids), pwm_consensus=[("".join("ACGT"[j] for j in pw[p].argmax(1))) for p in nova_ids],
                           hits_before=len(h0), positions_mutated=len(pos), hits_after_total=len(h1),
                           hits_after_key_outside_10nt=int(sum(abs(pm - 400) > 10 for _, pm, _, _ in h1)),
                           hits_after_positions=sorted({int(i - 400) for i, _, _, _ in h1}),
                           hits_before_within_10nt_key_position=int(sum(abs(pm - 400) <= 10 for _, pm, _, _ in h0)),
                           hits_before_start_positions=sorted({int(i - 400) for i, _, _, _ in h0}))
    # YCAY knockout C->G
    s = "".join("ACGTN"[x] for x in core)
    ycay = [mm.start() for mm in re.finditer(r"(?=[CT]CA[CT])", s)]
    yko = core.copy(); ypos = [i + 1 for i in ycay if abs(i + 1 - 400) > 10]
    for p in ypos:
        yko[p] = 2
    s2 = "".join("ACGTN"[x] for x in yko)
    out["ycay_ko"] = dict(n_ycay=len(ycay), mutated=len(ypos), ycay_after=len(re.findall(r"(?=[CT]CA[CT])", s2)),
                          nova1_pwm_hits_after_ycay_ko=len(scan(yko, nova_ids, pw, bgv)))
    print(out["nova1_ko"], out["ycay_ko"], flush=True)

    allowed = np.array([i for i in range(801) if abs(i - 400) > 10])
    def make_controls(kpos, n):
        rnd, near = [], []
        free = np.setdiff1d(allowed, kpos)
        for _ in range(n):
            c = core.copy()
            for p in rng.choice(free, len(kpos), replace=False):
                c[p] = rng.choice([x for x in range(4) if x != c[p]])
            rnd.append(c)
            c = core.copy(); used = set(kpos)
            for p in kpos:
                cand = [q for q in range(p - 10, p + 11) if 0 <= q <= 800 and abs(q - 400) > 10 and q not in used]
                q = int(rng.choice(cand)); used.add(q); c[q] = rng.choice([x for x in range(4) if x != c[q]])
            near.append(c)
        return rnd, near
    tests = {"NOVA1_PWM": (ko, sorted(pos)), "YCAY": (yko, ypos)}
    full = lambda c: np.concatenate([W["can_ref"][:WIN - 400], c, W["can_ref"][WIN + 401:]])  # noqa: E731
    kores = {}
    for tname, (kw, kpos) in tests.items():
        rnd, near = make_controls(list(kpos), 50)
        wins = [core, kw] + rnd + near
        with torch.no_grad():
            fw = torch.cat([trunk(torch.as_tensor(np.stack([full(c) for c in wins[s:s + 25]]), device=dev)).float() for s in range(0, len(wins), 25)])
        gn = []
        for seed in range(1, 21):
            m = Deviation("film", 384, X_np.shape[1], len(ct), n_sys, sys_idx).to(dev)
            m.load_state_dict(torch.load(R2 / f"runs/film_embed_fold0_seed{seed}_v2.pt", map_location=dev)); m.eval()
            with torch.no_grad():
                h = m.site(fw).double().cpu().numpy()
            Jg, Jb = Jn_seeds[seed - 1]
            g = h @ Jg + Jb; gn.append(g[:, :nr] + g[:, nr:])
            del m
        gn = np.stack(gn)  # [20, windows, 356]
        ens = gn.mean(0); d = ens - ens[0]
        dk, dr, dn = d[1], d[2:52], d[52:]
        z_r = (dk - dr.mean(0)) / dr.std(0); z_n = (dk - dn.mean(0)) / dn.std(0)
        ps = gn - gn[:, :1]
        zs_r = (ps[:, 1] - ps[:, 2:52].mean(1)) / ps[:, 2:52].std(1)
        kores[tname] = dict(n_mutated=len(kpos), nova1_ref_grad=float(ens[0, nova]), nova1_ko_change=float(dk[nova]),
                            nova1_ctrl_random_mean_sd=[float(dr[:, nova].mean()), float(dr[:, nova].std())],
                            nova1_ctrl_nearby_mean_sd=[float(dn[:, nova].mean()), float(dn[:, nova].std())],
                            z_random=float(z_r[nova]), z_nearby=float(z_n[nova]),
                            rank_abs_z_random=int((np.abs(z_r) > abs(z_r[nova])).sum() + 1), rank_abs_z_nearby=int((np.abs(z_n) > abs(z_n[nova])).sum() + 1),
                            seeds_z_gt2_random=int((zs_r[:, nova] > 2).sum()), seeds_z_lt_m2_random=int((zs_r[:, nova] < -2).sum()),
                            n_rbps_abs_z_random_gt2=int((np.abs(z_r) > 2).sum()), n_rbps_abs_z_nearby_gt2=int((np.abs(z_n) > 2).sum()),
                            nova1_ko_grad_sign_flip=bool(np.sign(ens[1, nova]) != np.sign(ens[0, nova])))
        print(tname, kores[tname], flush=True)
    out["knockout_recheck_canonical_ref"] = kores

    # ---- 4. sequence saliency of each RBP's neuron gradient at the canonical donor
    x = trunk.onehot[torch.as_tensor(W["can_ref"][None], device=dev).long()].transpose(1, 2).clone().requires_grad_(True)
    feats = []
    o = trunk.m.initial_conv(x); o, sk = trunk.m.initial_skip(o, 0)
    for seg in trunk.segments:
        for mod in seg:
            if isinstance(mod, ResidualUnit):
                o, sk = mod(o, sk)
            else:
                feats.append(o[:, :, HALF_CTX:-HALF_CTX]); o, sk = mod(o, sk)
    blocks = [torch.stack([f[:, :, FEAT_W - hh:FEAT_W + hh + 1].mean(-1) for f in feats], 1) for hh in (0, 50, 300)]
    fz = ((torch.stack(blocks, 2).reshape(1, -1) - trunk.mu) / trunk.sd)[0]
    out["saliency_forward_matches"] = float((fz.detach() - f4[0]).abs().max())
    Jt = np.zeros((384, 4, 801), np.float32)
    for kk in range(384):
        gx_ = torch.autograd.grad(fz[kk], x, retain_graph=True)[0][0, :, WIN - 400:WIN + 401]
        Jt[kk] = gx_.cpu().numpy()
    Jt = Jt.reshape(384, -1).astype(np.float64)
    S = np.zeros((nr, 4, 801))
    for seed in range(20):
        Jg, Jb = Jn_seeds[seed]
        V = (Jg[:, :nr] + Jg[:, nr:]).T  # [356, 32]
        S += (V @ hjac_seeds[seed] @ Jt).reshape(nr, 4, 801) / 20
    ref = core
    idx = np.arange(801)
    eff = np.stack([S[:, b, :] - S[:, ref, idx] for b in range(4)], 1)  # change when base b replaces ref
    mask_ref = np.zeros((4, 801), bool); mask_ref[ref, idx] = True
    mut = np.where(mask_ref[None], np.nan, eff)
    absd = np.nanmean(np.abs(mut), 1)  # [356, 801]
    outside = np.abs(idx - 400) > 10
    ypos_all = sorted({i + j for i in ycay for j in range(4) if abs(i + j - 400) > 10})
    pwm_pos = sorted({pm for _, pm, _, _ in h0 if abs(pm - 400) > 10})
    pwm_span = sorted({i + j for i, _, _, w in h0 for j in range(w) if abs(i + j - 400) > 10})
    res_sal = {}
    for lab, P in (("YCAY_all_positions", ypos_all), ("YCAY_C_positions", [p for p in ypos if True]), ("NOVA1_PWM_key_positions", pwm_pos), ("NOVA1_PWM_span_positions", pwm_span)):
        msk = np.zeros(801, bool); msk[P] = True; oth = outside & ~msk
        ratio = absd[:, msk].mean(1) / absd[:, oth].mean(1)
        res_sal[lab] = dict(n_positions=int(msk.sum()), nova1_ratio=float(ratio[nova]), nova1_rank_desc=rank_desc(ratio, nova),
                            nova2_ratio=float(ratio[names.index("NOVA2")]), median_ratio_all_rbps=float(np.median(ratio)),
                            q95_ratio=float(np.quantile(ratio, 0.95)))
    # where is NOVA1's gradient most sensitive
    top = np.argsort(-np.where(outside, absd[nova], -1))[:15]
    res_sal["nova1_top15_positions_rel_site"] = [int(p - 400) for p in top]
    res_sal["nova1_top15_seq_context"] = ["".join("ACGTN"[c] for c in core[max(p - 3, 0):p + 4]) for p in top]
    # first-order prediction of the YCAY knockout change in NOVA1 gradient vs the observed knockout change
    lin = sum(S[nova, 2, p] - S[nova, core[p], p] for p in ypos)
    res_sal["linear_pred_ycay_ko_change_nova1"] = float(lin)
    out["saliency"] = res_sal
    print(res_sal, flush=True)
    json.dump(out, open(OUTF, "w"), indent=1)


if __name__ == "__main__":
    main()
