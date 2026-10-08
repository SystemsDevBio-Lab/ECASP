#!/usr/bin/env python3
"""Evaluate round 1 of the ECASP redesign (ECASP_IMPROVEMENT_PLAN_zh.md, item 9) on the test chromosomes.

Models: the control and treatment base models (best validation epoch), and the original reference model of the
paper (trained on longest-transcript labels) for context.

Four label sets:
  A. original reference test set (longest GENCODE transcript per gene, original windows); also with positions that
     are splice sites of other GENCODE transcripts of the gene masked out of the negatives (masked, not deleted);
  B. control labels (union of all GENCODE transcripts of the gene);
  C. treatment labels (B plus our long-read transcripts);
  D. novel sites only: positives are sites labelled in C but not in B; negatives are positions labelled in neither.
B, C and D share one pass over the redesign test windows (identical in both datasets).

Metrics per class, averaged over acceptor and donor: AUPRC, top-k (k = number of true sites), F1 at 0.5, and for D
also recall at 0.5. Differences treatment minus control get a 95% interval from a gene-level bootstrap.

Usage: python eval_round1.py --gpu 0
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ecasp.train_base.model import SpliceAI  # noqa: E402

BASE = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008")
REF_DS = Path("/home1/xyf/data/openspliceai_tissue_data/create_data/dataset_reference_10000")
REF_MODEL = REPO / "checkpoints/spliceai_reference_baseline_model_best.pt"
W10K = np.asarray([11] * 8 + [21] * 4 + [41] * 4)
AR10K = np.asarray([1] * 4 + [4] * 4 + [10] * 4 + [25] * 4)
SL, FINE, COARSE, LO = 5000, 16000, 400, -8.0


def load_model(path, device):
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items() if k != "_rbp_metadata_blob"}
    m = SpliceAI(32, W10K, AR10K, apply_softmax=False)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if [k for k in missing if k != "_rbp_metadata_blob"] or unexpected:
        raise RuntimeError(f"{path}: missing {missing}, unexpected {unexpected}")
    return m.to(device).eval()


def gene_rows(datafile):
    with h5py.File(datafile, "r") as f:
        names = [x.decode() for x in f["NAME"][:]]
        chroms = [x.decode() for x in f["CHROM"][:]]
        strands = [x.decode() for x in f["STRAND"][:]]
        starts = [int(x) for x in f["TX_START"][:]]
        ends = [int(x) for x in f["TX_END"][:]]
        labels = f["LABEL"][:]
    rows = []
    for i in range(len(names)):
        lab = np.frombuffer(labels[i], dtype=np.uint8) - ord("0")
        rows.append(dict(name=names[i], chrom=chroms[i], strand=strands[i], start=starts[i], end=ends[i], lab=lab,
                         n_windows=-(-len(lab) // SL)))
    return rows


def genomic(row, off):
    return row["start"] + off if row["strand"] == "+" else row["end"] - off


def bidx(p, nb):
    return ((torch.log10(p.clamp_min(1e-8)) - LO) / (-LO) * nb).long().clamp(0, nb - 1)


def ap(pos, neg):
    tp = np.cumsum(pos[::-1]); fp = np.cumsum(neg[::-1]); P = tp[-1]
    if P == 0:
        return np.nan
    return float((tp / np.maximum(tp + fp, 1) * np.diff(np.concatenate([[0], tp])) / P).sum())


def topk(pos, neg):
    P = pos.sum(); tp = np.cumsum(pos[::-1]); tot = np.cumsum((pos + neg)[::-1])
    i = np.searchsorted(tot, P)
    if i >= len(tot):
        return float(tp[-1] / P)
    ptot = tot[i - 1] if i else 0; ptp = tp[i - 1] if i else 0
    return float((ptp + (P - ptot) / max(tot[i] - ptot, 1) * (tp[i] - ptp)) / P)


def f1_rec(pos, neg):
    nb = len(pos); t = int(np.ceil((np.log10(0.5) - LO) / (-LO) * nb))
    tp, fp, fn = pos[t:].sum(), neg[t:].sum(), pos[:t].sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1)), float(tp / max(pos.sum(), 1))


def metrics(h, pos_codes, neg_codes):
    """h [2 cls, n_codes, bins] -> macro metrics."""
    r = {"auprc": [], "topk": [], "f1": [], "recall05": []}
    for c in range(2):
        pos = h[c, pos_codes].sum(0); neg = h[c, neg_codes].sum(0)
        r["auprc"].append(ap(pos, neg)); r["topk"].append(topk(pos, neg))
        f, rc = f1_rec(pos, neg); r["f1"].append(f); r["recall05"].append(rc)
    return {k: float(np.mean(v)) for k, v in r.items()}


@torch.no_grad()
def run_pass(models, ds_file, codes_fn, n_codes, rows, device, batch=24):
    """Accumulate fine and per-gene coarse histograms of class probabilities by position code."""
    M = len(models)
    fine = torch.zeros(M, 2, n_codes, FINE, dtype=torch.float64, device=device)
    coarse = torch.zeros(len(rows), M, 2, n_codes, COARSE, dtype=torch.int32, device=device)
    win_gene = np.concatenate([[g] * r["n_windows"] for g, r in enumerate(rows)])
    win_j = np.concatenate([np.arange(r["n_windows"]) for r in rows])
    w = 0
    with h5py.File(ds_file, "r") as f:
        n = len(f.keys()) // 2
        for i in range(n):
            X = f[f"X{i}"][:]; Y = f[f"Y{i}"][0]
            for s in range(0, len(X), batch):
                x = torch.tensor(X[s:s + batch].transpose(0, 2, 1), dtype=torch.float32, device=device)
                valid = torch.tensor(Y[s:s + batch].sum(-1) > 0, device=device)
                B = x.shape[0]
                codes = np.full((2, B, SL), -1, np.int64); gidx = np.zeros((B, SL), np.int64)
                for k in range(B):
                    g, j = win_gene[w + s + k], win_j[w + s + k]
                    lo, hi = j * SL, min((j + 1) * SL, len(rows[g]["lab"]))
                    codes[:, k, :hi - lo] = codes_fn(g, lo, hi)
                    gidx[k] = g
                ct = torch.tensor(codes, device=device); gt = torch.tensor(gidx, device=device)
                for mi, m in enumerate(models):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p = torch.softmax(m(x).float(), 1).permute(0, 2, 1)
                    for c in range(2):
                        ok = valid & (ct[c] >= 0)
                        cc = ct[c][ok]; pp = p[..., c + 1][ok]; gg = gt[ok]
                        fi = bidx(pp, FINE)
                        fine[mi, c].view(-1).index_add_(0, cc * FINE + fi, torch.ones_like(fi, dtype=torch.float64))
                        ci = bidx(pp, COARSE)
                        idx = (((gg * M + mi) * 2 + c) * n_codes + cc) * COARSE + ci
                        coarse.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
            w += len(X)
            print(f"  {ds_file.parent.name}/{ds_file.name}: shard {i + 1}/{n}", flush=True)
    assert w == len(win_gene), (w, len(win_gene))
    return fine.cpu().numpy(), coarse.cpu().numpy()


def bootstrap(coarse, gene_names, evals, pairs, n_boot, seed=0):
    """evals: {name: (pos_codes, neg_codes)}; pairs: [(label, model_a, model_b)] -> 95% intervals of a - b."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(gene_names)); gi = np.array([uniq.index(g) for g in gene_names])
    C = coarse.reshape(coarse.shape[0], -1).astype(np.float64)
    out = {}
    draws = {}
    for b in range(n_boot):
        wts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(np.float64)[gi]
        H = (wts @ C).reshape(coarse.shape[1:])
        for ev, (pc, nc) in evals.items():
            for lab, a, bm in pairs:
                ma, mb = metrics(H[a], pc, nc), metrics(H[bm], pc, nc)
                for k in ma:
                    draws.setdefault((ev, lab, k), []).append(ma[k] - mb[k])
    for (ev, lab, k), v in draws.items():
        out.setdefault(ev, {}).setdefault(lab, {})[k] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--gpu", type=int, default=0)
    ap_.add_argument("--n-boot", type=int, default=500)
    args = ap_.parse_args()
    dev = f"cuda:{args.gpu}"; torch.cuda.set_device(dev)
    names = ["control", "treatment", "original_reference"]
    paths = [BASE / f"models/SpliceAI_round1_{a}_10000_seed1_rs1/seed1/models/model_best.pt" for a in ("control", "treatment")] + [REF_MODEL]
    models = [load_model(p, dev) for p in paths]
    out = {"models": dict(zip(names, map(str, paths)))}

    # Pass 1: redesign test windows, codes per class: 0 shared site, 1 novel (treatment only), 2 control only, 3 neither
    ctrl = gene_rows(BASE / "datasets/control/datafile_test.h5")
    trt = gene_rows(BASE / "datasets/treatment/datafile_test.h5")
    assert [r["name"] for r in ctrl] == [r["name"] for r in trt]

    def codes_union(g, lo, hi):
        lc, lt = ctrl[g]["lab"][lo:hi], trt[g]["lab"][lo:hi]
        res = []
        for cls in (1, 2):
            pc, pt = lc == cls, lt == cls
            res.append(np.where(pc & pt, 0, np.where(pt, 1, np.where(pc, 2, 3))))
        return np.stack(res)
    fine1, coarse1 = run_pass(models, BASE / "datasets/treatment/dataset_test.h5", codes_union, 4, trt, dev)
    ev1 = {"B_control_labels": ([0, 2], [1, 3]), "C_treatment_labels": ([0, 1], [2, 3]), "D_novel_sites_only": ([1], [3])}

    # Pass 2: original reference test windows; codes: 0 site, 1 negative, 2 negative that is a site of another
    # GENCODE transcript of the gene (taken from the control union labels by genomic position)
    ref = gene_rows(REF_DS / "datafile_test.h5")
    union_sites = {}
    for r in ctrl:
        for cls in (1, 2):
            for o in np.nonzero(r["lab"] == cls)[0]:
                union_sites.setdefault((r["chrom"], r["strand"], cls), set()).add(int(genomic(r, o)))

    union_sorted = {k: np.fromiter(v, np.int64, len(v)) for k, v in union_sites.items()}
    ref_codes = []
    for r in ref:
        gpos = genomic(r, np.arange(len(r["lab"])))
        per = []
        for cls in (1, 2):
            arr = union_sorted.get((r["chrom"], r["strand"], cls))
            alt = np.isin(gpos, arr) if arr is not None else np.zeros(len(gpos), bool)
            per.append(np.where(r["lab"] == cls, 0, np.where(alt, 2, 1)).astype(np.int8))
        ref_codes.append(np.stack(per))

    def codes_ref(g, lo, hi):
        return ref_codes[g][:, lo:hi]
    fine2, coarse2 = run_pass(models, REF_DS / "dataset_test.h5", codes_ref, 3, ref, dev)
    ev2 = {"A_original_reference": ([0], [1, 2]), "A_original_reference_masked": ([0], [1])}

    for mi, nm in enumerate(names):
        out[nm] = {**{e: metrics(fine1[mi], *v) for e, v in ev1.items()}, **{e: metrics(fine2[mi], *v) for e, v in ev2.items()}}
    counts = {e: {cls: int(fine1[0, c][v[0]].sum()) for c, cls in enumerate(("acceptor", "donor"))} for e, v in ev1.items()}
    counts["A_original_reference"] = {cls: int(fine2[0, c][[0]].sum()) for c, cls in enumerate(("acceptor", "donor"))}
    counts["A_masked_negatives"] = {cls: int(fine2[0, c][[2]].sum()) for c, cls in enumerate(("acceptor", "donor"))}
    out["positive_counts"] = counts
    pairs = [("treatment-control", 1, 0)]
    out["ci95_treatment_minus_control"] = {
        **bootstrap(coarse1, [r["name"] for r in trt], ev1, pairs, args.n_boot),
        **bootstrap(coarse2, [r["name"] for r in ref], ev2, pairs, args.n_boot)}
    (BASE / "results").mkdir(exist_ok=True)
    (BASE / "results/round1_eval_seed1.json").write_text(json.dumps(out, indent=1))
    for e in list(ev2) + list(ev1):
        print(f"== {e}")
        for nm in names:
            print(f"   {nm:20s}", {k: round(v, 4) for k, v in out[nm][e].items()})
        print("   treatment-control 95% CI", out["ci95_treatment_minus_control"][e]["treatment-control"])
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
