#!/usr/bin/env python3
"""Build the v13 test-run configs (Stage B of analysis_plan_v13.md) from the Stage A selections.

For each category: B1 per-ratio runs (global truncation, ratios (100, r), baselines at their r-best),
B2 one averaged-selection run (all five ratios), B3 four fold-wise target-only runs at (100, 10) with 10%-best baselines.
Writes configs/server_config_v13_{ab,hm}.json and logs/v13_{ab,hm}_expected.txt.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATS = {"ab": "All_Beauty", "hm": "Handmade_Products"}
METHODS = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]

for t, cat in CATS.items():
    src = json.loads((ROOT / "configs" / f"server_config_v11_{t}_core.json").read_text(encoding="utf-8"))
    sel = json.loads((ROOT / "logs" / "v13" / f"{cat}_selected.json").read_text(encoding="utf-8"))
    g = next(e for e in src["experiments"] if e["id"] == f"v11_{t}_g10")
    f = next(e for e in src["experiments"] if e["id"] == f"v11_{t}_sub100_f0")
    assert g["world_mode"] == "global_sparse" and f["world_mode"] == "target_fold_sub" and f["other_fraction"] == 1.0

    def cfgs(name):
        return {m: sel[m][name]["config"] for m in METHODS}   # same order as the paper -> same per-model seeds

    exps = [e for e in src["experiments"] if not e.get("enabled")]   # keep the disabled frozen entries
    for r in (100, 70, 50, 30, 10):
        e = copy.deepcopy(g)
        e.update({"id": f"v13_{t}_pr{r}", "ratios": [100, r] if r != 100 else [100, 10],
                  "modern_baseline_configs": cfgs(f"best_{r}"), "hp_version": f"v13_{cat}_best_r{r}"})
        exps.append(e)
    e = copy.deepcopy(g)
    e.update({"id": f"v13_{t}_avg", "ratios": [100, 70, 50, 30, 10],
              "modern_baseline_configs": cfgs("best_avg"), "hp_version": f"v13_{cat}_best_avg"})
    exps.append(e)
    for fold in range(4):
        e = copy.deepcopy(f)
        e.update({"id": f"v13_{t}_fw10_f{fold}", "ratios": [100, 10], "target_fold": fold,
                  "modern_baseline_configs": cfgs("best_10"), "hp_version": f"v13_{cat}_best_r10"})
        exps.append(e)
    out = copy.deepcopy(src); out["experiments"] = exps
    (ROOT / "configs" / f"server_config_v13_{t}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ids = [e["id"] for e in exps if e.get("enabled")]
    (ROOT / "logs" / f"v13_{t}_expected.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(t, len(ids), "enabled runs")
