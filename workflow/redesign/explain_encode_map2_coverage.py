#!/usr/bin/env python3
"""MAP2 coverage in the raw ENCODE knockdown rMATS tables (all events, mapped to our sites or not).

For every rMATS file of the manifest, every SE / A5SS / A3SS row whose gene symbol is MAP2: junction reads in the
knockdown and control samples, PSI, dPSI, FDR. Summarises how many MAP2 events have >= 20 junction reads in both
samples in each cell line, and whether any event touches the canonical donor of the DDD variant (hg38 209,696,350;
hg19 210,561,074 by liftover of the same base, checked here with the chain file).
Untrusted input: run with python -I.
Output: R2/explain/encode_kd/map2_coverage.json
Usage: python -I explain_encode_map2_coverage.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain_encode_events import Chain, CHAIN, EXT, OUT, count_sum, psi_mean  # noqa: E402


def main():
    man = pd.read_csv(EXT / "manifest.tsv", sep="\t"); man = man[man.kind == "rMATS"]
    chain = Chain(CHAIN)
    # hg19 position of the canonical donor: search the hg19 neighbourhood whose liftover lands on 209,696,350
    cand = np.arange(210_540_000, 210_580_000)
    qc, qp, fl = chain.lift("chr2", cand - 1)
    hit = cand[(qc == "chr2") & (qp + 1 == 209_696_350)]
    donor19 = int(hit[0]) if len(hit) else None
    rows = []
    for r in man.itertuples():
        for kind in ("SE", "A5SS", "A3SS"):
            df = pd.read_csv(Path(r.dir) / f"{kind}.MATS.JunctionCountOnly.txt", sep="\t")
            df = df.loc[:, ~df.columns.duplicated()]
            df = df[df.geneSymbol.astype(str).str.strip('"') == "MAP2"]
            for x in df.itertuples():
                coords = [int(v) for v in x[6:12]]
                ends = set(coords) | {c + 1 for c in coords}
                rows.append(dict(target=r.target, cell=r.cell, assay=r.assay, kind=kind,
                                 reads_kd=count_sum(x.IJC_SAMPLE_1) + count_sum(x.SJC_SAMPLE_1),
                                 reads_ctrl=count_sum(x.IJC_SAMPLE_2) + count_sum(x.SJC_SAMPLE_2),
                                 psi_kd=psi_mean(x.IncLevel1), psi_ctrl=psi_mean(x.IncLevel2), fdr=float(x.FDR),
                                 pval=float(x.PValue), coords=coords,
                                 touches_canonical_donor=bool(donor19 is not None and donor19 in ends)))
    T = pd.DataFrame(rows)
    out = dict(canonical_donor_hg19=donor19, rows=len(T))
    if len(T):
        T["both20"] = (T.reads_kd >= 20) & (T.reads_ctrl >= 20)
        T["dpsi"] = T.psi_kd - T.psi_ctrl
        T["sig"] = T.both20 & (T.fdr < 0.05) & (T.pval < 0.05) & (T.dpsi.abs() > 0.05)
        out.update(
            rows_by_cell=T.groupby("cell").size().to_dict(),
            median_control_reads_by_cell=T.groupby("cell").reads_ctrl.median().to_dict(),
            max_control_reads_by_cell=T.groupby("cell").reads_ctrl.max().to_dict(),
            rows_with_20_reads_both_by_cell=T.groupby("cell").both20.sum().astype(int).to_dict(),
            unique_events=int(T.coords.astype(str).nunique()),
            rows_touching_canonical_donor=int(T.touches_canonical_donor.sum()),
            canonical_donor_rows=T[T.touches_canonical_donor][["target", "cell", "kind", "reads_kd", "reads_ctrl", "psi_ctrl", "dpsi", "fdr"]]
            .sort_values("reads_ctrl", ascending=False).head(10).to_dict("records"),
            significant=T[T.sig][["target", "cell", "kind", "reads_kd", "reads_ctrl", "psi_ctrl", "dpsi", "fdr", "coords"]].to_dict("records"))
    (OUT / "map2_coverage.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
