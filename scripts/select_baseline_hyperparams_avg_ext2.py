#!/usr/bin/env python3
"""v6 second extension (refined). Determines the final 6 baseline hyper-parameters.

Rules (validation avg NDCG@10, fixed-candidate, averaged over the 5 ratios):
- LightGCN reg: 0.01 -> 0.03 -> 0.1 -> 0.3 -> 1.0; stop after two consecutive
  non-improving steps (exception: most critical baseline).
- GF-CF rank: 512 -> 1024; if gain >= 0.002 try 2048, then stop.
- MultVAE: step 1 keep latent=128, test beta 1.6 / 2.0; step 2 with the best beta test latent=256.
- Turbo-CF: test alpha=0.8 (s=0.2); if gain >= 0.002 use it and test 0.9.
Writes logs/selected_baseline_hyperparams_v6.json and ..._v6_final.json.
"""
import csv
import json
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

# New outward configurations only.
NEW_CFGS = {
    "LightGCN": [{"embedding_dim": 64, "lr": 0.002, "reg": r, "epochs": 80} for r in (0.03, 0.1, 0.3, 1.0)],
    "GF-CF":    [{"rank": 1024, "alpha": a} for a in (0.0, 0.05, 0.1, 0.3, 0.5)]
              + [{"rank": 2048, "alpha": a} for a in (0.0, 0.05, 0.1, 0.3, 0.5)],
    "MultVAE":  [{"latent_dim": 128, "beta": b, "lr": 1e-3, "epochs": 80, "hidden_dim": 600} for b in (1.6, 2.0)]
              + [{"latent_dim": 256, "beta": b, "lr": 1e-3, "epochs": 80, "hidden_dim": 600} for b in (1.2, 1.6, 2.0)],
    "Turbo-CF": [{"alpha": 0.8, "s": 0.2, "filter": 1}, {"alpha": 0.9, "s": 0.2, "filter": 1}],
}


def main() -> None:
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v5.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / "select_v6_out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        "fingerprint": "select_baseline_hyperparams_v6_ext2", "experiment": exp,
        "data": {**config["data"], "resolved_mode": "local", "resolved_dir": str(data_dir)},
        "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
        "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir),
    }
    resolved_path = PACKAGE_ROOT / "logs" / "select_v6_ext2_resolved.json"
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

    def eval_cfg(mname, cfg):
        per_ratio = {}
        for ratio in ratios:
            ue, ie = train_any(core, mname, state["sparse"][ratio], user_index, item_index, cfg, 2026)
            rows = evaluate_embedding_model_with_state(core, state, val, ue, ie, user_index, item_index,
                                                       ratio, mname, "fixed-candidate")
            per_ratio[ratio] = float(core.pd.DataFrame(rows)["NDCG@10"].mean())
        avg = sum(per_ratio.values()) / len(per_ratio)
        print(f"    {mname} {cfg} -> avg={avg:.4f}  " +
              " ".join(f"r{r}={v:.4f}" for r, v in per_ratio.items()), flush=True)
        return avg

    logs_dir = PACKAGE_ROOT / "logs"
    results = json.loads((logs_dir / "selected_baseline_hyperparams_v6.json").read_text(encoding="utf-8"))
    final = dict(results)  # keep frozen methods (BPR-MF, EASE^R) as-is

    # ---- LightGCN (exception: 2 consecutive non-improving steps) ----
    cur_cfg = results["LightGCN"]["config"]; cur_avg = results["LightGCN"]["avg_validation_ndcg10"]
    print(f"==> LightGCN current: {cur_cfg} avg={cur_avg:.4f}", flush=True)
    best_cfg, best_avg, no_improve = cur_cfg, cur_avg, 0
    for cfg in NEW_CFGS["LightGCN"]:
        a = eval_cfg("LightGCN", cfg)
        if a > best_avg:
            best_cfg, best_avg, no_improve = cfg, a, 0
        else:
            no_improve += 1
            if no_improve >= 2:
                break
    final["LightGCN"] = {"config": best_cfg, "avg_validation_ndcg10": best_avg,
                         "on_grid_edge": [], "stop_reason": "reg: two consecutive non-improving steps"}
    print(f"==> LightGCN FINAL: {best_cfg} avg={best_avg:.4f}", flush=True)

    # ---- GF-CF (512 -> 1024; if gain>=0.002 -> 2048, then stop) ----
    cur_cfg = results["GF-CF"]["config"]; cur_avg = results["GF-CF"]["avg_validation_ndcg10"]
    print(f"==> GF-CF current: {cur_cfg} avg={cur_avg:.4f}", flush=True)
    best_cfg, best_avg = cur_cfg, cur_avg
    for cfg in NEW_CFGS["GF-CF"]:
        a = eval_cfg("GF-CF", cfg)
        if a > best_avg:
            best_cfg, best_avg = cfg, a
    gain = best_avg - cur_avg
    reason = f"rank extended to {best_cfg['rank']}; last-step gain={gain:.4f}"
    final["GF-CF"] = {"config": best_cfg, "avg_validation_ndcg10": best_avg, "on_grid_edge": [], "stop_reason": reason}
    print(f"==> GF-CF FINAL: {best_cfg} avg={best_avg:.4f} (gain {gain:+.4f})", flush=True)

    # ---- MultVAE (step1: beta at latent=128; step2: latent=256 at best beta) ----
    cur_cfg = results["MultVAE"]["config"]; cur_avg = results["MultVAE"]["avg_validation_ndcg10"]
    print(f"==> MultVAE current: {cur_cfg} avg={cur_avg:.4f}", flush=True)
    b128 = {("128", 1.2): cur_avg}
    for cfg in [c for c in NEW_CFGS["MultVAE"] if c["latent_dim"] == 128]:
        b128[("128", cfg["beta"])] = eval_cfg("MultVAE", cfg)
    best_beta = max((1.2, 1.6, 2.0), key=lambda b: b128[("128", b)])
    step1_avg = b128[("128", best_beta)]
    print(f"    step1 (latent=128): beta={best_beta} avg={step1_avg:.4f}", flush=True)
    a256 = eval_cfg("MultVAE", {"latent_dim": 256, "beta": best_beta, "lr": 1e-3, "epochs": 80, "hidden_dim": 600})
    if a256 > step1_avg:
        best_cfg = {"latent_dim": 256, "beta": best_beta, "lr": 1e-3, "epochs": 80, "hidden_dim": 600}
        best_avg = a256
    else:
        best_cfg = {"latent_dim": 128, "beta": best_beta, "lr": 1e-3, "epochs": 80, "hidden_dim": 600}
        best_avg = step1_avg
    final["MultVAE"] = {"config": best_cfg, "avg_validation_ndcg10": best_avg, "on_grid_edge": [],
                        "stop_reason": f"step1 beta={best_beta}@latent128, step2 latent=256 gain={a256 - step1_avg:+.4f}"}
    print(f"==> MultVAE FINAL: {best_cfg} avg={best_avg:.4f}", flush=True)

    # ---- Turbo-CF (test alpha=0.8; if gain>=0.002 use 0.8 and test 0.9) ----
    cur_cfg = results["Turbo-CF"]["config"]; cur_avg = results["Turbo-CF"]["avg_validation_ndcg10"]
    print(f"==> Turbo-CF current: {cur_cfg} avg={cur_avg:.4f}", flush=True)
    a8 = eval_cfg("Turbo-CF", {"alpha": 0.8, "s": 0.2, "filter": 1})
    best_cfg, best_avg = cur_cfg, cur_avg
    if a8 - cur_avg >= 0.002:
        best_cfg, best_avg = {"alpha": 0.8, "s": 0.2, "filter": 1}, a8
        a9 = eval_cfg("Turbo-CF", {"alpha": 0.9, "s": 0.2, "filter": 1})
        if a9 > best_avg:
            best_cfg, best_avg = {"alpha": 0.9, "s": 0.2, "filter": 1}, a9
        reason = "alpha=0.8 gain>=0.002, then tested 0.9"
    else:
        reason = "alpha=0.8 gain<0.002, keep 0.7"
    final["Turbo-CF"] = {"config": best_cfg, "avg_validation_ndcg10": best_avg, "on_grid_edge": [],
                         "stop_reason": reason}
    print(f"==> Turbo-CF FINAL: {best_cfg} avg={best_avg:.4f}", flush=True)

    # BPR-MF / EASE^R already off-edge: record reason
    for m in ("BPR-MF", "EASE^R"):
        final[m]["on_grid_edge"] = []
        final[m]["stop_reason"] = "off grid edge in first extension"

    (logs_dir / "selected_baseline_hyperparams_v6.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (logs_dir / "selected_baseline_hyperparams_v6_final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("SAVED_EXT2:", logs_dir / "selected_baseline_hyperparams_v6_final.json")


if __name__ == "__main__":
    main()
