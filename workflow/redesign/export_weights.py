"""Export the fixed ECASP model and pooled parameters used for variant inference."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from round2_train import FOLDS, R2
from sys_score import Calibration, SiteLevels
from sys_train import SYS, condition_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Full-fit conditional checkpoint with anchored projection")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    trunk = Path(json.loads((R2 / "explain/indel_alignment/ddd_stage1_lr4e4_summary.json").read_text())["trunk"])
    d = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = d["config"]
    assert cfg["fold"] == -1 and cfg["cond_span"] in ("anchored", "anchored_posthoc") and cfg["inputs"] == ["emb_lr4e4"]
    assert cfg["condition"] == "rbp368rec" and d["train_systems"].all() and d["proj"] is not None
    names = ["system:" + s for s in SYS]
    with np.load(condition_file(cfg), allow_pickle=True) as expr:
        assert expr["conditions"][145:160].tolist() == names
        d["log_cpm"] = expr["log_cpm"][145:160].copy()
        d["systems"] = SYS
        d["genes"] = [str(g) for g in expr["rbp_names"]]
        d["is_rbp"] = expr["is_rbp"].astype(bool)
    assert d["log_cpm"].shape == (15, 714) and d["is_rbp"].sum() == 368
    with np.load(R2 / "usage_reads/counts.npz", allow_pickle=True) as counts:
        assert counts["conditions"][145:160].tolist() == names
    shutil.copyfile(trunk, out / "sequence.pt")
    # Keep the model tensors intact. Ship only aggregate system profiles and no cell records.
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in d.items()},
               out / "usage.pt")

    # Match the fixed offsets used in the study. SiteLevels resolves repeated genomic keys.
    levels = SiteLevels()
    table = pd.DataFrame([(*key, levels.level[i]) for key, i in levels.index.items()
                          if np.isfinite(levels.level[i])],
                         columns=["chrom", "strand", "type", "pos", "logit"])
    table.to_csv(out / "site_logits.tsv.gz", sep="\t", index=False,
                 compression={"method": "gzip", "mtime": 0})
    curves = [Calibration(f) for f in FOLDS]
    np.savez(out / "calibration.npz", x=np.stack([c.x for c in curves]), y=np.stack([c.y for c in curves]))
    print(f"Exported {len(table)} pooled site logits, {len(curves)} calibration curves and both layers")


if __name__ == "__main__":
    main()
