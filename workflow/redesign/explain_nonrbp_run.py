#!/usr/bin/env python3
"""Launch the non-RBP control training runs (round2_train.py, unchanged), N_PAR concurrent runs per GPU.

Main comparison (identical command, only --condition differs):
  film --inputs embed --loss mse --train-sites alt --lr 3e-4 --wd 1e-2, folds 0-4, seeds 1 and 2, panels
  rbp (rbp_expression.npz), matched1-3, topvar, random (ctrl_<panel>.npz); tag _ctrl_<panel>
References with the same settings (seeds 1, 2, folds 0-4): identity design (learned cell-type + system embedding, no
expression; tag _ctrl_identity) and offset design (one shift per cell type from RBP expression; tag _ctrl_offset).
Fold 0 only, seeds 3-10 (and 11-20 with --fold0-last 20), all six panels: more models for the attribution and MAP2
analyses. Runs whose result file already exists are skipped.
Second set (explain_nonrbp_build2.py): --panels twin rbp_pc10 matched1_pc10 ... --no-refs --fold0-panels twin
Usage: python explain_nonrbp_run.py [--par 3] [--fold0-last 10] [--panels ...] [--no-refs] [--fold0-panels ...]
"""
import argparse
import subprocess
import time
from pathlib import Path

PY = "/home1/xyf/.conda/envs/opensp4/bin/python"
HERE = Path(__file__).resolve().parent
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
LOG = R2 / "explain/nonrbp_control/logs"
PANELS = {"rbp": "rbp_expression.npz", **{p: f"ctrl_{p}.npz" for p in ["matched1", "matched2", "matched3", "topvar", "random"]}}
COMMON = ["--inputs", "embed", "--loss", "mse", "--train-sites", "alt", "--lr", "3e-4", "--wd", "1e-2"]


def cond_file(p):
    return PANELS.get(p, f"ctrl_{p}.npz")


def jobs(last, panels, refs, fold0_panels):
    out = []
    for seed in (1, 2):
        for fold in range(5):
            for p in panels:
                out.append((f"film_{p}_f{fold}_s{seed}", ["--design", "film", "--condition", cond_file(p), "--tag", f"_ctrl_{p}"], fold, seed))
            for d in (("identity", "offset") if refs else ()):
                out.append((f"{d}_f{fold}_s{seed}", ["--design", d, "--tag", f"_ctrl_{d}"], fold, seed))
    for seed in range(3, last + 1):
        for p in fold0_panels:
            f = cond_file(p)
            out.append((f"film_{p}_f0_s{seed}", ["--design", "film", "--condition", f, "--tag", f"_ctrl_{p}"], 0, seed))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--par", type=int, default=3); ap.add_argument("--fold0-last", type=int, default=10)
    ap.add_argument("--panels", nargs="+", default=list(PANELS)); ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--fold0-panels", nargs="+", default=list(PANELS)); args = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    queue = jobs(args.fold0_last, args.panels, not args.no_refs, args.fold0_panels); running = {0: [], 1: []}; done = 0; t0 = time.time()
    while queue or any(running.values()):
        for gpu in running:
            running[gpu] = [p for p in running[gpu] if p.poll() is None]
            while queue and len(running[gpu]) < args.par:
                name, extra, fold, seed = queue.pop(0)
                design = extra[1]; tag = extra[-1]
                if (R2 / f"runs/{design}_embed_fold{fold}_seed{seed}{tag}.json").exists():
                    continue
                cmd = [PY, str(HERE / "round2_train.py"), *extra, *COMMON, "--fold", str(fold), "--seed", str(seed), "--gpu", str(gpu)]
                running[gpu].append(subprocess.Popen(cmd, stdout=open(LOG / f"{name}.log", "w"), stderr=subprocess.STDOUT))
                done += 1
        time.sleep(5)
    print(f"launched {done} runs, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
