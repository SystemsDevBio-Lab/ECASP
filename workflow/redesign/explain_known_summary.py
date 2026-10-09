#!/usr/bin/env python3
"""Positive controls, summary: collects cases.json (literature pairs), sets.json (base rates, SRRM4 microexons),
planted_*.json (planted regulators) and map2_vs_baserate.json into round2/explain/known/summary.json.

Case criteria (primary model set):
  data switch      covered group cell types differ from the others in the expected direction (one-sided Mann-Whitney
                   p < 0.05, >= 2 group and >= 5 other cell types with >= 30 spanning reads)
  model predicts   predicted group-minus-others difference in the expected direction and Pearson r > 0 (p < 0.05)
                   between predicted and observed centred deviations across covered cell types
  named (strict)   best family member: ensemble rank <= 10 by |attribution|, expected sign, expected sign in >= 80% of seeds
  named (relaxed)  ensemble rank <= 10 and expected sign
  specific         the case's signed attribution exceeds 95% of the same regulator's attributions at background sites
  module named     module of the best member: rank <= 3 by |sum|, expected sign in >= 80% of seeds
Usage: python explain_known_summary.py
"""
import json
from pathlib import Path

import pandas as pd

R2 = Path("/home2/xyf/project/OpenSpliceAI/redesign_20261008/round2")
OUT = R2 / "explain/known"


def main():
    cases = json.loads((OUT / "cases.json").read_text())
    rows = []
    for c in cases["cases"]:
        r = dict(case=c["case"], gene=c["gene"], event=c["event"], regulators=",".join(c["regulators"]), chrom=c["chrom"])
        if "primary" not in c:
            r.update(status=c.get("status", "no result"), data_switch=False, model_predicts=False, named_strict=False,
                     named_relaxed=False, specific=False, module_named=False)
            rows.append(r); continue
        p = c["primary"]; b = p["best_family_member"]; v = p["regulators"][b]
        r.update(status="tested", seeds=p["n_seeds"], group_covered=c["group_covered"], observed_effect=c["observed_effect_logit"],
                 observed_p=c["observed_effect_p"], data_switch=c["data_switch"], pred_corr=p["pred_obs_corr"],
                 predicted_effect=p["predicted_effect_logit"], model_predicts=p["model_predicts"], regulator=b, rank=v["rank_abs"],
                 sign_ok=v["sign_ok"], seed_sign_ok=v["per_seed_sign_ok_fraction"],
                 seeds_top10=sum(x <= 10 for x in v["per_seed_rank_abs"]), named_strict=p["rbp_named"],
                 named_relaxed=bool(v["rank_abs"] <= 10 and v["sign_ok"]), background_top10_rate=v["background_top10_rate"],
                 background_percentile=v["background_percentile_signed"], specific=v["specific"], module_named=p["module_named"],
                 final2_rank=c["secondary"]["regulators"][b]["rank_abs"] if "secondary" in c else None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["full_chain_strict"] = df.data_switch & df.model_predicts & df.named_strict
    df["full_chain_relaxed_specific"] = df.data_switch & df.model_predicts & df.named_relaxed & df.specific
    n = len(df); sw = df.data_switch
    frac = dict(pairs_with_site=n, untestable_classical_pairs=len(cases["untestable"]),
                data_switch=int(sw.sum()), model_predicts_given_switch=int((sw & df.model_predicts).sum()),
                named_strict_given_switch=int((sw & df.named_strict).sum()), named_relaxed_given_switch=int((sw & df.named_relaxed).sum()),
                specific_given_switch=int((sw & df.specific).sum()), module_named_given_switch=int((sw & df.module_named).sum()),
                full_chain_strict=int(df.full_chain_strict.sum()), full_chain_relaxed_specific=int(df.full_chain_relaxed_specific.sum()),
                named_strict_any=int(df.named_strict.sum()), named_relaxed_any=int(df.named_relaxed.sum()))
    sets = json.loads((OUT / "sets.json").read_text())
    planted = {}
    for f in sorted((OUT / "planted").glob("planted_*.json")):
        d = json.loads(f.read_text())
        planted[f.stem] = dict(kappa=d["kappa"], best_epochs=[x["best_epoch"] for x in d["runs"]],
                               validation_corr=[round(x["validation_corr"], 3) for x in d["runs"]],
                               per_rbp={r: dict(targets_top10=v["targets"]["top10_ensemble"], non_targets_top10=v["non_targets"]["top10_ensemble"],
                                                targets_top10_single_seed=v["targets"]["top10_single_seed"],
                                                auc_signed=v.get("auc_signed_attribution_targets_vs_non"),
                                                planted_group_deviation=v["targets"].get("planted_group_deviation_mean"),
                                                predicted_group_deviation=v["targets"].get("predicted_group_deviation_mean"),
                                                seed_spearman_targets=v["seed_pairwise_spearman_targets"])
                                        for r, v in d["per_rbp"].items()})
    m2 = json.loads((OUT / "map2_vs_baserate.json").read_text())
    g = m2["groups"]["neuron_and_sensory_training"]
    out = dict(fractions=frac, cases=df.to_dict(orient="records"), untestable=cases["untestable"],
               base_rates={k: dict(n=sets["n_sites"][k], most_frequent_top10=sets[k]["most_frequent_top10"][:8],
                                   between_site_spearman=sets[k]["between_site_spearman_mean"],
                                   between_seed_spearman=sets[k]["between_seed_spearman_same_site_mean"],
                                   half_ensemble_spearman=sets[k]["half_ensemble_spearman_same_site_median"])
                           for k in ("epithelia", "neurons", "splanchnic_LPM", "QKI_top")},
               microexons=sets["neurons"]["microexons"], nova1_base_rate=sets["neurons"]["NOVA1"],
               initialization=sets["initialization"], planted=planted,
               map2={k: {kk: g[k][kk] for kk in ("predicted_centred_deviation_in_group", "nova1_rank_abs", "nova1_rank_signed",
                                                  "nova1_value", "half_ensemble_spearman", "local_gradxinput_nova1_rank_abs")}
                     for k in g})
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(df[["case", "status", "data_switch", "model_predicts", "regulator", "rank", "sign_ok", "seed_sign_ok", "seeds_top10",
              "background_top10_rate", "background_percentile", "specific", "module_named"]].to_string())
    print(json.dumps(frac, indent=1))


if __name__ == "__main__":
    main()
