#!/usr/bin/env python3
"""ENCODE RBP knockdown splicing tables (Van Nostrand et al. 2020): download the rMATS outputs for the RBPs in our
condition vector.

ENCODE stores, for every shRNA (and some CRISPR) knockdown RNA-seq experiment of the Graveley lab in HepG2 and K562,
three "differential splicing quantifications" tar files on hg19: rMATS (full depth), rMATS_norm (subsampled to equal
depth) and MISO. The file alias names the target RBP, the batch and the cell line, for example
  brenton-graveley:rMATS.HNRNPH1-BGKcLV06-K562.MATS_output.tar
This script lists the released files from the ENCODE REST API, keeps rMATS and rMATS_norm files whose target is one of
the 356 RBPs of rbp_expression.npz, downloads them to the external directory, and unpacks the skipped-exon (SE),
alternative 3' (A3SS) and alternative 5' (A5SS) tables. Downloaded content is never executed; tar members are
checked for safe relative paths before extraction.

Output: external/encode_kd/manifest.tsv (file accession, kind, target, cell line, assay, experiment, local paths).
Usage: python -I explain_encode_download.py [--threads 8]
"""
import argparse
import json
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EXT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/external/encode_kd")
R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
API = "https://www.encodeproject.org"
KEEP = ("SE.MATS.JunctionCountOnly.txt", "A3SS.MATS.JunctionCountOnly.txt", "A5SS.MATS.JunctionCountOnly.txt")


def get_json(url, path):
    if not path.exists():
        subprocess.run(["curl", "-sS", "--retry", "3", "-o", str(path), url], check=True, timeout=600)
    return json.loads(path.read_text())


def parse_alias(alias):
    # e.g. brenton-graveley:rMATS_norm.APOBEC3C-BGKLV25-K562.MATS_Norm_output.2018.tar
    body = alias.split(":", 1)[1]
    kind, rest = body.split(".", 1)
    tag = rest.split(".", 1)[0]
    parts = tag.split("-")
    return kind, "-".join(parts[:-2]), parts[-2], parts[-1]


def fetch(row):
    acc = row["accession"]; tgz = EXT / "tars" / f"{acc}.tar.gz"; out = EXT / "rmats" / acc
    if not (out / "done").exists():
        if not tgz.exists() or tgz.stat().st_size != row["file_size"]:
            subprocess.run(["curl", "-sSL", "--retry", "3", "-o", str(tgz), f"{API}{row['href']}"], check=True, timeout=1800)
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                name = Path(m.name).name
                if m.isfile() and name in KEEP and not m.name.startswith("/") and ".." not in Path(m.name).parts:
                    src = tf.extractfile(m); (out / name).write_bytes(src.read())
        (out / "done").write_text("ok")
    return acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=8); args = ap.parse_args()
    (EXT / "tars").mkdir(parents=True, exist_ok=True); (EXT / "rmats").mkdir(exist_ok=True); (EXT / "meta").mkdir(exist_ok=True)
    files = get_json(f"{API}/search/?type=File&output_type=differential+splicing+quantifications&status=released"
                     f"&format=json&limit=all&frame=object", EXT / "meta/files.json")["@graph"]
    exps = {}
    for assay in ("shRNA+RNA-seq", "CRISPR+RNA-seq"):
        d = get_json(f"{API}/search/?type=Experiment&assay_title={assay}&format=json&limit=all&field=accession"
                     f"&field=assay_title&field=target.label&field=biosample_ontology.term_name&field=status",
                     EXT / f"meta/experiments_{assay.split('+')[0]}.json")
        for e in d["@graph"]:
            exps[e["@id"]] = e
    e = np.load(R2 / "condition/rbp_expression.npz", allow_pickle=True); ours = set(e["rbp_names"])
    rows = []
    for f in files:
        kind, target, batch, cell = parse_alias(f["aliases"][0])
        if kind not in ("rMATS", "rMATS_norm") or target not in ours:
            continue
        ex = exps.get(f["dataset"], {})
        label = ex.get("target", {}).get("label")
        assert label is None or label == target, (f["accession"], label, target)
        rows.append(dict(accession=f["accession"], kind=kind, target=target, batch=batch, cell=cell,
                         assay=ex.get("assay_title", "unknown"), experiment=f["dataset"].strip("/").split("/")[-1],
                         href=f["href"], file_size=f["file_size"]))
    print(f"{len(rows)} files to fetch ({sum(r['kind'] == 'rMATS' for r in rows)} rMATS)", flush=True)
    with ThreadPoolExecutor(args.threads) as pool:
        for i, acc in enumerate(pool.map(fetch, rows)):
            if (i + 1) % 50 == 0:
                print(f"  {i + 1} done", flush=True)
    with open(EXT / "manifest.tsv", "w") as fo:
        cols = ["accession", "kind", "target", "batch", "cell", "assay", "experiment", "file_size"]
        fo.write("\t".join(cols + ["dir"]) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in cols) + f"\t{EXT / 'rmats' / r['accession']}\n")
    print("manifest written", flush=True)


if __name__ == "__main__":
    sys.exit(main())
