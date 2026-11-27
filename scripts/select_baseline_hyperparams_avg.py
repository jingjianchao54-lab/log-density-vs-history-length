#!/usr/bin/env python3
"""v6 hyper-parameter selection for the six collaborative baselines.

Same objective as the SAUIR-Hybrid fusion weights: validation NDCG@10 (fixed-candidate),
AVERAGED over the five retention ratios. For every configuration the model is trained
separately on the retained interactions at each ratio and evaluated on the validation
users at that ratio. The best configuration is then frozen for all ratios.
Writes logs/selected_baseline_hyperparams_v6.json and logs/select_v6_grid.csv.
Usage (from the project root, e.g. sauir_v5/):  python scripts/select_baseline_hyperparams_avg.py
"""
import csv
import json
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

GRIDS = {
    "BPR-MF":   [{"embedding_dim": d, "lr": lr, "reg": 1e-4, "epochs": 80} for d in (32, 64, 128) for lr in (0.005, 0.01, 0.02)],
    "LightGCN": [{"embedding_dim": 64, "lr": lr, "reg": r, "epochs": 80} for lr in (0.001, 0.002, 0.005, 0.01) for r in (1e-5, 1e-4, 1e-3)],
    "EASE^R":   [{"lam": l} for l in (0.5, 1, 5, 10, 50, 100, 500, 1000)],
    "GF-CF":    [{"rank": k, "alpha": a} for k in (64, 128, 256) for a in (0.0, 0.05, 0.1, 0.3, 0.5)],
    "MultVAE":  [{"latent_dim": d, "beta": b, "lr": 1e-3, "epochs": 80, "hidden_dim": 600} for d in (32, 64, 128) for b in (0.1, 0.2, 0.4, 0.6, 0.8)],
    "Turbo-CF": [{"alpha": a, "s": s, "filter": 1} for a in (0.3, 0.5, 0.7) for s in (0.6, 0.8, 1.0)],
}


def main() -> None:
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v5.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / "select_v6_out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "fingerprint": "select_baseline_hyperparams_v6", "experiment": exp,
        "data": {**config["data"], "resolved_mode": "local", "resolved_dir": str(data_dir)},
        "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
        "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir),
    }
    resolved_path = PACKAGE_ROOT / "logs" / "select_v6_resolved.json"
    resolved_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    os.environ.update({
        "SAUIR_CONFIG_PATH": str(resolved_path), "SAUIR_OUTPUT_DIR": str(out_dir), "SAUIR_DATA_DIR": str(data_dir),
        "SAUIR_SBERT_NAME": str(model_path), "SAUIR_DEPENDENCY_OUTPUTS_JSON": "{}", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str((PACKAGE_ROOT / config["cache"]["hf_home"]).resolve()),
        "SENTENCE_TRANSFORMERS_HOME": str((PACKAGE_ROOT / config["cache"]["sentence_transformers_home"]).resolve()),
    })
    from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
    from q2_suite import train_any

    ctx = Q2Context()
    state = prepare_all_beauty(ctx)
    core = ctx.core
    users = sorted(state["train"].user_id.astype(str).unique())
    user_index = {v: i for i, v in enumerate(users)}
    item_index = {v: i for i, v in enumerate(state["pool"])}
    val = state["validation"]
    ratios = list(core.RATIOS)

    grid_rows, results = [], {}
    for mname, grid in GRIDS.items():
        best_cfg, best_avg = None, -1.0
        for cfg in grid:
            per_ratio = {}
            for ratio in ratios:
                ue, ie = train_any(core, mname, state["sparse"][ratio], user_index, item_index, cfg, 2026)
                rows = evaluate_embedding_model_with_state(core, state, val, ue, ie, user_index, item_index,
                                                           ratio, mname, "fixed-candidate")
                per_ratio[ratio] = float(core.pd.DataFrame(rows)["NDCG@10"].mean())
            avg = sum(per_ratio.values()) / len(per_ratio)
            print(f"{mname} {cfg} -> avg validation NDCG@10={avg:.4f}  " +
                  " ".join(f"r{r}={v:.4f}" for r, v in per_ratio.items()), flush=True)
            grid_rows.append({"method": mname, "config": json.dumps(cfg), "avg_ndcg10": avg,
                              **{f"ndcg10_r{r}": v for r, v in per_ratio.items()}})
            if avg > best_avg:
                best_cfg, best_avg = cfg, avg
        on_edge = []
        for key in best_cfg:
            values = sorted({c[key] for c in grid})
            if len(values) > 1 and best_cfg[key] in (values[0], values[-1]):
                on_edge.append(key)
        results[mname] = {"config": best_cfg, "avg_validation_ndcg10": best_avg, "on_grid_edge": on_edge}
        print(f"==> {mname} BEST: {best_cfg} avg NDCG@10={best_avg:.4f} edge={on_edge}", flush=True)

    logs = PACKAGE_ROOT / "logs"
    (logs / "selected_baseline_hyperparams_v6.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(logs / "select_v6_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys())); w.writeheader(); w.writerows(grid_rows)
    print("SAVED:", logs / "selected_baseline_hyperparams_v6.json")


if __name__ == "__main__":
    main()
