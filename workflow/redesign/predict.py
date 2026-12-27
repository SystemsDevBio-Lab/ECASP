"""Predict splice-site usage or variant effects with the released seed-27021 model."""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pysam
import torch

from round2_train import FOLDS
from round2_trunk import TrunkFeatures, WIN
from sys_score import SiteLevels, SysModel, logit, score_events, usage
from sys_train import SYS
from variant_align import EVENTS, Variant, encode, model_probs, ref_matches, ref_window

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "checkpoints/seed27021"
DIST = 50


class ReleasedLevels(SiteLevels):
    """Fixed pooled logits and the calibration used for each chromosome in the event table."""

    def __init__(self, chrom):
        sites = pd.read_csv(WEIGHTS / "site_logits.tsv.gz", sep="\t")
        sites = sites.loc[sites.chrom == chrom]
        self.index = {(chrom, s, t, p): i for i, (s, t, p) in
                      enumerate(zip(sites.strand, sites.type, sites.pos))}
        self.level = sites.logit.to_numpy()
        # For validation/test chromosomes the study took offsets from the first scoring pass.
        self.fold = next((i for i, chromosomes in FOLDS.items() if chrom in chromosomes), 0)
        with np.load(WEIGHTS / "calibration.npz") as curves:
            self.x, self.y = curves["x"][self.fold], curves["y"][self.fold]

    def calibrate(self, p):
        return np.interp(logit(np.asarray(p, float)), self.x, self.y)


def reference_slice(chrom, pos, ref_length, fasta):
    if fasta is None:
        header, *lines = (ROOT / "examples/predict/map2_grch38.fa").read_text().splitlines()
        contig, interval = header[1:].split(":")
        start, end = map(int, interval.split("-"))
        sequence = "".join(lines)
        assert contig == chrom and len(sequence) == end - start + 1
    else:
        with pysam.FastaFile(str(fasta)) as genome:
            length = genome.get_reference_length(chrom)
            if pos + ref_length - 1 > length:
                raise ValueError("Requested position or REF extends past the chromosome")
            start = max(1, pos - DIST - WIN)
            end = min(length, pos + ref_length - 1 + DIST + WIN)
            sequence = genome.fetch(chrom, start - 1, end)
    return SimpleNamespace(seq={chrom: encode(sequence)}, start=start)


@torch.no_grad()
def predict_site(genome, chrom, pos, strand, site_type, trunk, model, levels):
    window = ref_window(genome, chrom, pos, strand)
    probabilities = model_probs(trunk, [window], model.dev)[0]
    p = float(probabilities[0 if site_type == "acceptor" else 1, probabilities.shape[1] // 2])
    _, observed = levels.get(chrom, strand, site_type, pos)
    baseline = observed if np.isfinite(observed) else levels.calibrate(p)
    features = trunk(torch.as_tensor(window[None], device=model.dev)).cpu().numpy()
    shift = model.deviation(features)
    u = usage([baseline], shift)[0]
    return dict(sequence_probability=p, baseline="observed" if np.isfinite(observed) else "calibrated",
                usage=dict(zip(SYS, u)), centered_logit_shift=dict(zip(SYS, shift[0])))


def predict_variant(genome, variant, strand, threshold, trunk, model, levels):
    events, ref, alt, scores, seq = score_events(
        genome, trunk, [variant], [strand], [model], levels.calibrate, levels, thr=threshold, dist=DIST)
    deltas = {k: float(seq[f"seq_DS_{k}"][0]) for k in EVENTS}
    results = []
    for i, event in enumerate(events):
        results.append(dict(event=event["event"], pos_ref=event["pos_ref"], pos_alt=event["pos_alt"],
                            baseline="observed" if event["level_observed"] else "calibrated",
                            p_ref=event["p_ref"], p_alt=event["p_alt"],
                            usage_ref=dict(zip(SYS, ref[i])), usage_alt=dict(zip(SYS, alt[i])),
                            signed_change=dict(zip(SYS, scores[i]))))
    return dict(sequence_delta=deltas, sequence_score=max(deltas.values()), threshold=threshold, events=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--example", action="store_true", help="MAP2 chr2:209696351:G:T on the + strand")
    inputs.add_argument("--variant", metavar="CHROM:POS:REF:ALT", help="one GRCh38 variant, genomic alleles")
    inputs.add_argument("--site", metavar="CHROM:POS:TYPE", help="1-based exonic position, donor or acceptor")
    parser.add_argument("--fasta", type=Path, help="indexed GRCh38 FASTA with chr-prefixed contigs")
    parser.add_argument("--strand", choices=["+", "-"], help="transcript strand")
    parser.add_argument("--threshold", type=float, default=0.1, help="minimum sequence delta for usage scoring")
    parser.add_argument("--device", default="cpu", help="cpu or a PyTorch CUDA device")
    args = parser.parse_args()
    if args.example:
        if args.fasta or args.strand:
            parser.error("--example supplies its own reference and strand")
        args.variant, args.strand = "chr2:209696351:G:T", "+"
    elif not args.fasta or not args.strand:
        parser.error("supply --fasta and --strand for your own variant or site")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    query = args.variant or args.site
    pattern = r"(chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)):([1-9][0-9]*):"
    match = re.fullmatch(pattern + (r"([ACGT]+):([ACGT]+)" if args.variant else r"(acceptor|donor)"), query)
    if not match:
        parser.error("expected e.g. chr2:209696351:G:T or chr2:209696350:donor")
    chrom, pos = match[1], int(match[2])
    genome = reference_slice(chrom, pos, len(match[3]) if args.variant else 1, args.fasta)
    if args.variant:
        variant = Variant(chrom, pos, match[3], match[4])
        if variant.ref == variant.alt or not ref_matches(genome, variant):
            parser.error("REF must match the genomic reference and differ from ALT")

    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    trunk = TrunkFeatures(0, np.zeros(384, np.float32), np.ones(384, np.float32),
                          model_path=WEIGHTS / "sequence_seed1.pt").to(args.device).eval()
    model = SysModel(WEIGHTS / "r368kdspan_seed27021.pt", args.device, bundled=True)
    levels = ReleasedLevels(chrom)
    if args.variant:
        result = predict_variant(genome, variant, args.strand, args.threshold, trunk, model, levels)
    else:
        result = predict_site(genome, chrom, pos, args.strand, match[3], trunk, model, levels)
    print(json.dumps(dict(query=query, strand=args.strand, seed=model.config["seed"],
                          calibration_fold=levels.fold, **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
