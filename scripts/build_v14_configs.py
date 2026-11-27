#!/usr/bin/env python3
"""Build the v14 test-run configs (analysis_plan_v14.md) from the second plan's seed-2026 configs.

  python build_v14_configs.py fw       D6: four fold-wise target-only runs per category (q = 1.0, seed 2026) with the
                                       baselines at the settings selected in the fold-wise world (logs/v14).
  python build_v14_configs.py density  D5: for seeds 2027-2030, global truncation, the random density series
                                       (q = 0.1 ... 1.0, four folds) and the time cut (four folds), ratios 100/10.
                                       Each run is the seed-2026 run of configs/server_config_v11_<t>_core.json with
                                       only the id and the seed changed. Two config files per category (stream a:
                                       2027-2028, stream b: 2029-2030).
Writes configs/server_config_v14*.json and logs/v14/v14*_expected.txt.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATS = {"ab": "All_Beauty", "hm": "Handmade_Products"}
METHODS = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]   # same order as the paper -> same per-model seeds
SUFFIXES = ["g10"] + [f"sub{q}_f{k}" for q in (10, 30, 50, 70, 100) for k in range(4)] + [f"tc_f{k}" for k in range(4)]
STREAMS = {"a": (2027, 2028), "b": (2029, 2030)}
LOGS = ROOT / "logs" / "v14"


def write(name, src, exps, expected_name):
    out = copy.deepcopy(src)
    out["experiments"] = [e for e in src["experiments"] if not e.get("enabled")] + exps   # keep the disabled frozen entries
    (ROOT / "configs" / name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ids = [e["id"] for e in exps]
    assert len(ids) == len(set(ids))
    (LOGS / expected_name).write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(name, len(ids), "enabled runs")


def main(mode):
    LOGS.mkdir(parents=True, exist_ok=True)
    for t, cat in CATS.items():
        src = json.loads((ROOT / "configs" / f"server_config_v11_{t}_core.json").read_text(encoding="utf-8"))
        by_id = {e["id"]: e for e in src["experiments"] if e.get("enabled")}
        if mode == "fw":
            sel = json.loads((LOGS / f"{cat}_fw_selected.json").read_text(encoding="utf-8"))["selected"]
            cfgs = {m: sel[m]["config"] for m in METHODS}
            exps = []
            for k in range(4):
                e = copy.deepcopy(by_id[f"v11_{t}_sub100_f{k}"])
                assert e["world_mode"] == "target_fold_sub" and e["other_fraction"] == 1.0 and e["seed"] == 2026
                e.update({"id": f"v14_{t}_fwt_f{k}", "ratios": [100, 10], "modern_baseline_configs": cfgs,
                          "hp_version": f"v14_{cat}_fw_r10"})
                exps.append(e)
            write(f"server_config_v14f_{t}.json", src, exps, f"v14f_{t}_expected.txt")
        elif mode == "density":
            for stream, seeds in STREAMS.items():
                exps = []
                for seed in seeds:
                    for suf in SUFFIXES:
                        e = copy.deepcopy(by_id[f"v11_{t}_{suf}"])
                        assert e["seed"] == 2026 and e["ratios"] == [100, 10], (suf, e["seed"], e["ratios"])
                        e.update({"id": f"v14_{t}_s{seed}_{suf}", "seed": seed})
                        exps.append(e)
                write(f"server_config_v14d_{t}_{stream}.json", src, exps, f"v14d_{t}_{stream}_expected.txt")
        else:
            raise SystemExit("mode must be fw or density")


if __name__ == "__main__":
    main(sys.argv[1])
