#!/usr/bin/env python3
"""v14 (fourth analysis plan, analysis_plan_v14.md), design D6: selection within the fold-wise design.

Validation users keep the 10% of their history that global truncation keeps; every other user keeps the full
training history. Every distinct setting in logs/v13/<category>_grid.csv is trained on this log (seed 2026) and scored
by fixed-candidate NDCG@10 of the validation users at 10%. Ties go to the setting listed first. No new setting.
Before the grid, the paper setting of each method is also scored on the globally truncated 10% log and must reproduce
the value stored in the v13 grid file (exactly for the untrained methods, within 0.005 for the trained ones);
otherwise the script stops.
Writes logs/v14/<category>_fw_grid.csv and logs/v14/<category>_fw_selected.json.
Usage (project root):
  python scripts/select_v14.py --category All_Beauty
  add --smoke for a short check (reproduction check and one setting per method, written to logs/v14_smoke).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

METHODS = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]
KEYS = ["user_id", "date", "source_row"]
TOL = {"EASE^R": 1e-9, "GF-CF": 1e-9, "Turbo-CF": 1e-9, "BPR-MF": 5e-3, "LightGCN": 5e-3, "MultVAE": 5e-3}


def setup(category):
    """Identical to select_v13.setup apart from the output names."""
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v6.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data = {**config["data"], "main_category": category, "max_records_main": 100000000,
            "required_files": [f"{category}.jsonl"]}
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / f"select_v14_out_{category}").resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {"fingerprint": f"select_v14_{category}", "experiment": exp,
                "data": {**data, "resolved_mode": "local", "resolved_dir": str(data_dir)},
                "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
                "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir)}
    rp = PACKAGE_ROOT / "logs" / f"select_v14_resolved_{category}.json"
    rp.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    os.environ.update({"SAUIR_CONFIG_PATH": str(rp), "SAUIR_OUTPUT_DIR": str(out_dir), "SAUIR_DATA_DIR": str(data_dir),
                       "SAUIR_SBERT_NAME": str(model_path), "SAUIR_DEPENDENCY_OUTPUTS_JSON": "{}", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str((PACKAGE_ROOT / config["cache"]["hf_home"]).resolve()),
                       "SENTENCE_TRANSFORMERS_HOME": str((PACKAGE_ROOT / config["cache"]["sentence_transformers_home"]).resolve())})


def read_grid(category):
    """Distinct (method, config) pairs of the v13 grid, in file order, with their stored global 10% score."""
    out, seen = [], set()
    with open(PACKAGE_ROOT / "logs" / "v13" / f"{category}_grid.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cfg = json.loads(row["config"])
            k = row["method"] + "|" + json.dumps(cfg, sort_keys=True)
            if k in seen:
                continue
            seen.add(k)
            out.append({"method": row["method"], "tag": row["tag"], "config": cfg, "global_r10": float(row["ndcg10_r10"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    grid = read_grid(args.category)
    counts = {m: sum(g["method"] == m for g in grid) for m in METHODS}
    print("grid settings:", counts, "total", len(grid), flush=True)
    setup(args.category)
    from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
    from q2_suite import train_any
    ctx = Q2Context(); state = prepare_all_beauty(ctx); core = ctx.core
    assert state.get("category") == args.category, "main-category patch not applied"
    users = sorted(state["train"].user_id.astype(str).unique())
    ui = {v: i for i, v in enumerate(users)}; ii = {v: i for i, v in enumerate(state["pool"])}
    val = state["validation"]; n_items = len(state["pool"])
    print(f"category={args.category} train_users={len(users)} pool_items={n_items} validation={len(val)}", flush=True)

    # the fold-wise validation world
    train = state["train"]; s10 = state["sparse"][10]
    val_users = set(val.user_id.astype(str))
    in_train = train.user_id.astype(str).isin(val_users); in_s10 = s10.user_id.astype(str).isin(val_users)
    world = core.pd.concat([train[~in_train], s10[in_s10]], ignore_index=True)
    world = world.sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    diag = {"validation_users": len(val_users), "train_rows": int(len(train)), "global10_rows": int(len(s10)),
            "world_rows": int(len(world)), "world_share": float(len(world) / len(train)),
            "world_rows_per_pool_item": float(len(world) / n_items),
            "validation_rows_full": int(in_train.sum()), "validation_rows_kept": int(in_s10.sum())}
    print("world:", json.dumps(diag), flush=True)
    assert diag["validation_rows_kept"] < diag["validation_rows_full"], "validation users were not truncated"

    def score(m, cfg, frame):
        ue, ie = train_any(core, m, frame, ui, ii, cfg, 2026)
        return float(core.pd.DataFrame(evaluate_embedding_model_with_state(
            core, state, val, ue, ie, ui, ii, 10, m, "fixed-candidate"))["NDCG@10"].mean())

    # reproduction check: the first (paper) setting of each method on the global 10% log
    repro = {}
    for m in METHODS:
        g = next(x for x in grid if x["method"] == m)
        s = score(m, g["config"], s10)
        repro[m] = {"config": g["config"], "stored": g["global_r10"], "now": s}
        print(f"repro {m}: stored={g['global_r10']:.10f} now={s:.10f}", flush=True)
        if abs(s - g["global_r10"]) > TOL[m]:
            print(f"REPRO_FAIL {m}", flush=True); sys.exit(3)

    todo = [next(x for x in grid if x["method"] == m) for m in METHODS] if args.smoke else grid
    rows = []
    for g in todo:
        t0 = time.time(); s = score(g["method"], g["config"], world)
        rows.append({"method": g["method"], "tag": g["tag"], "config": json.dumps(g["config"], sort_keys=True),
                     "fw_r10": s, "global_r10": g["global_r10"], "seconds": round(time.time() - t0, 1)})
        print(f"{g['method']} [{g['tag']}] {g['config']} -> fw={s:.4f} (global {g['global_r10']:.4f}, {time.time() - t0:.0f}s)",
              flush=True)

    selected = {}
    for m in METHODS:
        mine = [r for r in rows if r["method"] == m]
        best = mine[0]
        for r in mine[1:]:
            if r["fw_r10"] > best["fw_r10"]:   # strict: ties keep the setting listed first
                best = r
        selected[m] = {"config": json.loads(best["config"]), "fw_r10": best["fw_r10"], "tag": best["tag"],
                       "settings_scored": len(mine)}
        print(f"==> {m}: {selected[m]['config']} fw={best['fw_r10']:.4f} ({len(mine)} settings)", flush=True)

    out = PACKAGE_ROOT / "logs" / ("v14_smoke" if args.smoke else "v14"); out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.category}_fw_selected.json").write_text(
        json.dumps({"world": diag, "reproduction": repro, "selected": selected}, indent=2, default=str), encoding="utf-8")
    with open(out / f"{args.category}_fw_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("SAVED:", out, "settings:", len(rows), flush=True)


if __name__ == "__main__":
    main()
