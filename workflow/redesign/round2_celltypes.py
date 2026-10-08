#!/usr/bin/env python3
"""Round 2 condition units (ECASP_IMPROVEMENT_PLAN_zh.md, items 10 and 20): fine cell types of the 15 developmental
systems used by ECASP with at least 200 cells ("not_in" excluded), and the held-out list: inside each system, about 20%
of its cell types chosen at random (at least one), none from systems with only one or two cell types.

Output: cell_types.tsv (cell_type, system, n_cells, n_embryos, held_out) in the round-2 data directory.
Usage: python round2_celltypes.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

META = "/home2/xyf/project/Multi_Omic/data/gene_matrix_Illumina/cell_meta_final.aligned.tsv"
OUT = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
SYSTEMS = ["IM", "blood", "craniofacial", "endoderm", "endothelium", "epidermis", "head mesoderm", "limb",
           "neural progenitor", "neuron", "schwann", "sensory neuron", "somatic LPM", "somite", "splanchnic LPM"]
MIN_CELLS, HOLD_FRAC, SEED = 200, 0.2, 20261008


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(META, sep="\t", usecols=["developmental_system", "cell_type", "emb_id"])
    m = m[m.developmental_system.isin(SYSTEMS) & ~m.cell_type.astype(str).str.contains("not_in")]
    ct = (m.groupby("cell_type").agg(system=("developmental_system", lambda s: s.mode().iloc[0]),
                                     n_cells=("cell_type", "size"), n_embryos=("emb_id", "nunique"))
          .reset_index())
    print(f"fine cell types in the 15 systems: {len(ct)}")
    ct = ct[ct.n_cells >= MIN_CELLS].sort_values(["system", "cell_type"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    ct["held_out"] = False
    for sysname, g in ct.groupby("system"):
        if len(g) <= 2:
            continue
        k = max(1, int(round(HOLD_FRAC * len(g))))
        ct.loc[rng.choice(g.index.values, k, replace=False), "held_out"] = True
    ct.to_csv(OUT / "cell_types.tsv", sep="\t", index=False)
    summ = ct.groupby("system").agg(types=("cell_type", "size"), held_out=("held_out", "sum"), cells=("n_cells", "sum"))
    print(summ.to_string())
    print(f"kept {len(ct)} cell types with >= {MIN_CELLS} cells; held out {int(ct.held_out.sum())}")


if __name__ == "__main__":
    main()
