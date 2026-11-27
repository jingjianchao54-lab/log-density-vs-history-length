#!/usr/bin/env python3
"""Write configs/server_config_v6.json (matched, full suite) and server_config_v6_asym.json
(asymmetric main benchmark only) with the v6 baseline hyper-parameters.
Usage (from the project root):  python make_v6_configs.py"""
import json
from pathlib import Path

sel = json.loads(Path("logs/selected_baseline_hyperparams_v6.json").read_text(encoding="utf-8"))
order = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]
hp = {m: sel[m]["config"] for m in order}
c = json.loads(Path("configs/server_config_v5.json").read_text(encoding="utf-8"))
for e in c["experiments"]:
    if "modern_baseline_configs" in e:
        e["modern_baseline_configs"] = hp
    if e["id"] != "canonical_v2":
        e["hp_version"] = "v6_avg_over_ratios"      # forces new fingerprints
Path("configs/server_config_v6.json").write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
a = json.loads(json.dumps(c))
for e in a["experiments"]:
    if e["id"] == "q2_baseline_fairness_full_ranking":
        e["world_mode"] = "user_only"; e["enabled"] = True
    else:
        e["enabled"] = False
Path("configs/server_config_v6_asym.json").write_text(json.dumps(a, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(hp, indent=1))
