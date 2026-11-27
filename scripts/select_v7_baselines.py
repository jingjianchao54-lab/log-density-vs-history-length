#!/usr/bin/env python3
"""Hyper-parameter selection of the six collaborative baselines on a new main category (v7).

Same objective and rule as the All Beauty (v6) selection described in the manuscript:
  * objective: validation NDCG@10 under fixed-candidate ranking, averaged over the five
    retention ratios; each configuration is re-trained at every ratio (seed 2026);
  * starting grid: every one of the 120 settings evaluated on All Beauty (scripts/v6_search_space.json),
    so no baseline gets a smaller search than it had on All Beauty;
  * edge rule: while the best value of a tuned parameter lies on the edge of the values tried,
    step one further out along that axis; accept a step only if it gains >= 0.002; stop when a
    step gains less than 0.002, after two consecutive steps without gain, or at a natural bound.
Writes logs/selected_baseline_hyperparams_v7.json and logs/select_v7_grid.csv.
Usage (project root):  python scripts/select_v7_baselines.py --category Handmade_Products 2>&1 | tee logs/select_v7.log
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

TUNED = {"BPR-MF": ["embedding_dim", "lr"], "LightGCN": ["lr", "reg"], "EASE^R": ["lam"],
         "GF-CF": ["rank", "alpha"], "Turbo-CF": ["alpha", "s"], "MultVAE": ["latent_dim", "beta"]}
MIN_GAIN = 0.002


def step(param, value, up, n_items):
    """One step outward; returns None when a natural bound would be crossed."""
    if param in ("embedding_dim", "latent_dim"):
        v = value * 2 if up else value // 2; ok = 8 <= v <= 512
    elif param == "lr":
        v = value * 2 if up else value / 2; ok = 1e-4 <= v <= 0.05
    elif param == "reg":
        v = float(f"{value * math.sqrt(10) if up else value / math.sqrt(10):.2g}"); ok = 1e-7 <= v <= 10
    elif param == "lam":
        v = value * 5 if up else value / 2; ok = 0.01 <= v <= 1e5
    elif param == "rank":
        v = value * 2 if up else value // 2; ok = 8 <= v <= min(4096, n_items - 1)
    elif param == "alpha":
        v = round(value + 0.1, 3) if up else round(value - 0.05, 3); ok = 0.0 <= v <= 1.0
    elif param == "beta":
        v = round(value + 0.4, 3) if up else round(value / 2, 3); ok = 0.01 <= v <= 4.0
    elif param == "s":
        v = round(value + 0.2, 3) if up else round(value / 2, 3); ok = 0.05 <= v <= 2.0
    else:
        return None
    return v if ok and v != value else None


def setup(category):
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v6.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data = {**config["data"], "main_category": category, "max_records_main": 100000000,
            "required_files": [f"{category}.jsonl"]}
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / "select_v7_out").resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {"fingerprint": f"select_v7_{category}", "experiment": exp,
                "data": {**data, "resolved_mode": "local", "resolved_dir": str(data_dir)},
                "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
                "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir)}
    rp = PACKAGE_ROOT / "logs" / "select_v7_resolved.json"; rp.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    os.environ.update({"SAUIR_CONFIG_PATH": str(rp), "SAUIR_OUTPUT_DIR": str(out_dir), "SAUIR_DATA_DIR": str(data_dir),
                       "SAUIR_SBERT_NAME": str(model_path), "SAUIR_DEPENDENCY_OUTPUTS_JSON": "{}", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str((PACKAGE_ROOT / config["cache"]["hf_home"]).resolve()),
                       "SENTENCE_TRANSFORMERS_HOME": str((PACKAGE_ROOT / config["cache"]["sentence_transformers_home"]).resolve())})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--category", required=True); args = ap.parse_args()
    setup(args.category)
    from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
    from q2_suite import train_any
    ctx = Q2Context(); state = prepare_all_beauty(ctx); core = ctx.core
    assert state.get("category") == args.category, "patch_v7_main_category.py has not been applied"
    users = sorted(state["train"].user_id.astype(str).unique())
    ui = {v: i for i, v in enumerate(users)}; ii = {v: i for i, v in enumerate(state["pool"])}
    val = state["validation"]; ratios = list(core.RATIOS); n_items = len(state["pool"])
    print(f"category={args.category} train_users={len(users)} pool_items={n_items} validation={len(val)}", flush=True)
    rows, seen = [], {}

    def score(m, cfg):
        key = (m, json.dumps(cfg, sort_keys=True))
        if key in seen:
            return seen[key]
        per = {}
        for r in ratios:
            ue, ie = train_any(core, m, state["sparse"][r], ui, ii, cfg, 2026)
            per[r] = float(core.pd.DataFrame(evaluate_embedding_model_with_state(
                core, state, val, ue, ie, ui, ii, r, m, "fixed-candidate"))["NDCG@10"].mean())
        avg = sum(per.values()) / len(per); seen[key] = avg
        rows.append({"method": m, "config": json.dumps(cfg), "avg_ndcg10": avg, **{f"ndcg10_r{r}": v for r, v in per.items()}})
        print(f"{m} {cfg} -> avg={avg:.4f} " + " ".join(f"r{r}={v:.4f}" for r, v in per.items()), flush=True)
        return avg

    space = json.loads((PACKAGE_ROOT / "scripts" / "v6_search_space.json").read_text(encoding="utf-8"))
    final = {}
    for m in TUNED:
        cfgs = [x["config"] for x in space if x["method"] == m]
        for cfg in cfgs:
            if m == "GF-CF" and cfg["rank"] > n_items - 1:
                continue
            score(m, cfg)
        tried = lambda: [json.loads(k[1]) for k in seen if k[0] == m]
        best = max(tried(), key=lambda c: seen[(m, json.dumps(c, sort_keys=True))])
        best_s = seen[(m, json.dumps(best, sort_keys=True))]
        notes = []
        for _round in range(3):
            changed = False
            for p in TUNED[m]:
                values = sorted({c[p] for c in tried()})
                if len(values) < 2 or best[p] not in (values[0], values[-1]):
                    continue
                up = best[p] == values[-1]
                cur, misses = dict(best), 0
                while True:
                    nv = step(p, cur[p], up, n_items)
                    if nv is None:
                        notes.append(f"{p}: natural bound at {cur[p]}"); break
                    trial = dict(cur); trial[p] = nv
                    s = score(m, trial)
                    if s - best_s >= MIN_GAIN:
                        best, best_s, cur, misses, changed = trial, s, trial, 0, True
                        notes.append(f"{p}: {nv} accepted ({s:.4f})")
                    elif s > best_s:
                        notes.append(f"{p}: {nv} gained {s - best_s:+.4f} < {MIN_GAIN}, stop"); break
                    else:
                        misses += 1; cur = trial
                        if misses == 2:
                            notes.append(f"{p}: two steps without gain, stop at {best[p]}"); break
            if not changed:
                break
        final[m] = {"config": best, "avg_validation_ndcg10": best_s, "settings_tried": len(tried()), "edge_notes": notes}
        print(f"==> {m} FINAL {best} avg={best_s:.4f} tried={len(tried())} | " + "; ".join(notes), flush=True)

    logs = PACKAGE_ROOT / "logs"
    (logs / "selected_baseline_hyperparams_v7.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    with open(logs / "select_v7_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("SAVED:", logs / "selected_baseline_hyperparams_v7.json", "total settings:", len(rows))


if __name__ == "__main__":
    main()
