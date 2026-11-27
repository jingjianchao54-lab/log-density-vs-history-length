#!/usr/bin/env python3
"""Write configs/server_config_v7.json: the v6 matched-data suite on a second main category.

Enabled (same settings as v6 except the category and the re-selected baseline hyper-parameters):
  q2_baseline_fairness_full_ranking, q2_component_ablation, q2_multiseed_stability,
  q2_statistical_inference (inputs: the three above), q2_sparse_history_subgroups.
Disabled (not part of the v7 replication, see analysis_plan_v7.md): fusion/heuristic sensitivity,
Clothing transfer, robustness stress, robustness gate.
Usage (project root):  python make_v7_configs.py --category Handmade_Products
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--category", required=True); args = ap.parse_args()
sel = json.loads(Path("logs/selected_baseline_hyperparams_v7.json").read_text(encoding="utf-8"))
order = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]
hp = {m: sel[m]["config"] for m in order}
c = json.loads(Path("configs/server_config_v6.json").read_text(encoding="utf-8"))
c["data"]["main_category"] = args.category
c["data"]["max_records_main"] = 100000000
c["data"]["required_files"] = [f"{args.category}.jsonl"]
keep = {"q2_baseline_fairness_full_ranking", "q2_component_ablation", "q2_multiseed_stability",
        "q2_statistical_inference", "q2_sparse_history_subgroups"}
for e in c["experiments"]:
    if e["id"] == "canonical_v2":
        continue
    if "modern_baseline_configs" in e:
        e["modern_baseline_configs"] = hp
    e["hp_version"] = f"v7_{args.category}"
    e["world_mode"] = "global_sparse"
    if e["id"] in keep:
        e["enabled"] = True
    else:
        e["enabled"] = False
        e["reason_disabled"] = "not part of the v7 second-category replication (analysis_plan_v7.md)"
    if e["id"] == "q2_statistical_inference":
        e["depends_on"] = ["q2_baseline_fairness_full_ranking", "q2_component_ablation", "q2_multiseed_stability"]
        e["inference_inputs"] = {k: v for k, v in e["inference_inputs"].items() if k in e["depends_on"]}
Path("configs/server_config_v7.json").write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote configs/server_config_v7.json for", args.category)
print(json.dumps(hp, indent=1))
