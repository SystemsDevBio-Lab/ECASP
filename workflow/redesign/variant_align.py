#!/usr/bin/env python3
"""Coordinate alignment for variants of any length: SNVs, insertions, deletions and multi-base replacements
(ECASP_IMPROVEMENT_PLAN_zh.md, section 1, item 34).

Convention (genomic + orientation, 1-based VCF positions, no anchor base assumed): the variant replaces the reference
span [pos, pos + len(ref)) by the alternative allele, which occupies [pos, pos + len(alt)) of the alternative sequence.
  reference -> alternative   r < pos: r;  pos <= r < pos + len(ref), k = r - pos: r if k < len(alt), else deleted;
                             r >= pos + len(ref): r + len(alt) - len(ref)
  alternative -> reference   a < pos: a;  pos <= a < pos + len(alt), k = a - pos: pos + min(k, len(ref) - 1);
                             a >= pos + len(alt): a - len(alt) + len(ref)
Every alternative position is attached to exactly one reference position; the extra bases of a lengthening variant are
attached to the last reference base of the span.

Stage 1 (splice-site probabilities of the round-1 model): the reference profile is read at reference positions
pos - dist .. pos + dist; the alternative profile at a reference position is the maximum over the alternative positions
attached to it, and 0 if none is (deleted base). For VCF indels with an anchor base this is SpliceAI's rule: deleted
bases get probability 0, inserted bases are max-pooled with the anchor. The alternative position that gave the maximum
is kept, so that a gain at an inserted base can be located in the alternative sequence.
Stage 2 (site features): the alternative window of a site is centred on its alternative position and cut from the
alternative sequence; a site whose base is deleted has no alternative window.
"""
import numpy as np
import torch

from round2_trunk import HALF_CTX, WIN

COMP = np.array([3, 2, 1, 0, 4], np.uint8)
_CODE = np.full(256, 4, np.uint8)
for _i, _c in enumerate("ACGT"):
    _CODE[ord(_c)] = _i; _CODE[ord(_c.lower())] = _i
EVENTS = ["AG", "AL", "DG", "DL"]  # acceptor gain, acceptor loss, donor gain, donor loss


def encode(s):
    return _CODE[np.frombuffer(s.encode(), np.uint8)]


class Variant:
    def __init__(self, chrom, pos, ref, alt):
        self.chrom, self.pos, self.ref, self.alt = chrom, int(pos), ref, alt
        self.lr, self.la = len(ref), len(alt); self.d = self.la - self.lr
        self.alt_codes = encode(alt)

    def ref_to_alt(self, r):
        """Alternative positions of reference positions r; -1 = deleted."""
        r = np.asarray(r, np.int64); k = r - self.pos
        return np.where(k < 0, r, np.where(k >= self.lr, r + self.d, np.where(k < self.la, r, -1)))

    def alt_to_ref(self, a):
        a = np.asarray(a, np.int64); k = a - self.pos
        return np.where(k < 0, a, np.where(k >= self.la, a - self.d, self.pos + np.minimum(k, self.lr - 1)))


def ref_codes_at(g, chrom, r):
    """Reference bases at genomic positions r (1-based), N outside the chromosome."""
    s = g.seq[chrom]; r = np.asarray(r, np.int64)
    # A fetched FASTA slice retains genomic coordinates. Whole chromosomes start at 1.
    index = r - getattr(g, "start", 1)
    ok = (index >= 0) & (index < len(s)); out = np.full(len(r), 4, np.uint8)
    out[ok] = s[index[ok]]
    return out


def ref_matches(g, v):
    return v.chrom in g.seq and np.array_equal(ref_codes_at(g, v.chrom, np.arange(v.pos, v.pos + v.lr)), encode(v.ref))


def alt_codes(g, v, lo, hi):
    """Alternative-sequence bases at alternative positions lo..hi (inclusive)."""
    a = np.arange(lo, hi + 1)
    out = ref_codes_at(g, v.chrom, np.where(a < v.pos, a, a - v.d))
    k = a - v.pos; m = (k >= 0) & (k < v.la)
    out[m] = v.alt_codes[k[m]]
    return out


def oriented(codes, strand):
    return codes if strand == "+" else COMP[codes[::-1]]


def ref_window(g, chrom, q, strand, half=WIN):
    """Reference window centred on genomic position q, transcript orientation (as round2_trunk.Genome.windows)."""
    return oriented(ref_codes_at(g, chrom, np.arange(q - half, q + half + 1)), strand)


def alt_window(g, v, q_alt, strand, half=WIN):
    """Window of the alternative sequence centred on alternative position q_alt, transcript orientation."""
    return oriented(alt_codes(g, v, q_alt - half, q_alt + half), strand)


# ----------------------------------------------------------------------------------------------- stage 1
@torch.no_grad()
def model_probs(trunk, codes, dev, bs=32):
    """Acceptor and donor probabilities [n, 2, L - 2 HALF_CTX] of equal-length inputs [n, L], in input orientation."""
    out = []
    for s in range(0, len(codes), bs):
        x = trunk.onehot[torch.as_tensor(np.stack(codes[s:s + bs]), device=dev).long()].transpose(1, 2)
        out.append(torch.softmax(trunk.m(x).float(), 1)[:, 1:].cpu().numpy())
    return np.concatenate(out)


def stage1_profiles(trunk, g, variants, strands, dev, dist=50, bs=32, raw=False):
    """Reference and aligned alternative profiles at reference positions pos-dist..pos+dist, genomic orientation.

    Returns Pr, Pa [n, 2, 2 dist + 1] and A [n, 2, 2 dist + 1] (the alternative position giving each aligned maximum,
    -1 for deleted bases); with raw=True also the unaligned alternative profiles (genomic orientation, alternative
    positions pos - dist onwards), for checks."""
    n, w = len(variants), 2 * dist + 1
    Pr = np.zeros((n, 2, w), np.float32); Pa = np.zeros((n, 2, w), np.float32); A = np.full((n, 2, w), -1, np.int64)
    ref_in = [ref_window(g, v.chrom, v.pos, s, HALF_CTX + dist) for v, s in zip(variants, strands)]
    for s0 in range(0, n, 512):
        p = model_probs(trunk, ref_in[s0:s0 + 512], dev, bs)
        for k in range(len(p)):
            Pr[s0 + k] = p[k] if strands[s0 + k] == "+" else p[k][:, ::-1]
    # alternative inputs cover alternative positions pos - dist .. pos + dist + max(d, 0), grouped by length
    ext = np.array([max(v.d, 0) for v in variants]); R = [None] * n
    for e in np.unique(ext):
        ix = np.nonzero(ext == e)[0]
        alt_in = [oriented(alt_codes(g, variants[i], variants[i].pos - dist - HALF_CTX,
                                     variants[i].pos + dist + e + HALF_CTX), strands[i]) for i in ix]
        for s0 in range(0, len(ix), 512):
            p = model_probs(trunk, alt_in[s0:s0 + 512], dev, bs)
            for k in range(len(p)):
                i = ix[s0 + k]; v = variants[i]
                pg = p[k] if strands[i] == "+" else p[k][:, ::-1]  # genomic orientation, alt positions pos - dist + j
                if raw:
                    R[i] = pg
                a = v.pos - dist + np.arange(pg.shape[1]); j = v.alt_to_ref(a) - v.pos + dist
                ok = (j >= 0) & (j < w)
                for jj, aa, col in zip(j[ok], a[ok], np.nonzero(ok)[0]):
                    for c in range(2):
                        if A[i, c, jj] < 0 or pg[c, col] > Pa[i, c, jj]:
                            Pa[i, c, jj] = pg[c, col]; A[i, c, jj] = aa
    return (Pr, Pa, A, R) if raw else (Pr, Pa, A)


def delta_scores(Pr, Pa, A, pos, dist=50):
    """SpliceAI-style deltas within +-dist from genomic-orientation profiles: score, reference position, alternative
    position (-1 = deleted base), and the two probabilities, for acceptor gain / loss and donor gain / loss."""
    off = np.arange(-dist, dist + 1); n = np.arange(len(Pr)); res = {}
    for k, (cls, sgn) in zip(EVENTS, [(0, 1), (0, -1), (1, 1), (1, -1)]):
        d = sgn * (Pa[:, cls] - Pr[:, cls]); j = d.argmax(1)
        res[f"seq_DS_{k}"] = d[n, j]; res[f"seq_DP_{k}"] = np.asarray(pos) + off[j]; res[f"seq_DPalt_{k}"] = A[n, cls, j]
        res[f"seq_pref_{k}"] = Pr[n, cls, j]; res[f"seq_palt_{k}"] = Pa[n, cls, j]
    return res
