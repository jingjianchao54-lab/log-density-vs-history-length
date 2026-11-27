#!/usr/bin/env python3
"""v13 (third analysis plan, analysis_plan_v13.md): extended and per-ratio tuning of the six collaborative baselines.

Validation users only; same code path, seed (2026), world (global truncation) and objective as the paper's selection.
Writes logs/v13/<category>_grid.csv, logs/v13/<category>_selected.json.
Usage (project root):
  python scripts/select_v13.py --category All_Beauty --paper-config configs/server_config_v11_ab_core.json
  python scripts/select_v13.py --category Handmade_Products --paper-config configs/server_config_v11_hm_core.json
  add --smoke for a two-minute check (one setting per method, nothing written to logs/v13).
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

METHODS = ["BPR-MF", "LightGCN", "EASE^R", "GF-CF", "Turbo-CF", "MultVAE"]   # same order as the paper's configs
MIN_GAIN = 0.002
SIZE_KEY = {"LightGCN": "embedding_dim", "BPR-MF": "embedding_dim", "MultVAE": "latent_dim"}
TRAINED = ["LightGCN", "BPR-MF", "MultVAE"]
CURVE_EPOCHS = [10, 20, 40, 80, 160, 320]


def key_of(m, cfg):
    return m + "|" + json.dumps(cfg, sort_keys=True)


def new_grid(m, paper):
    """New settings of the third plan, built around the paper's configuration."""
    out = []
    if m == "LightGCN":
        for d in (32, 64, 128, 256):
            for ep in (80, 200, 400):
                for lr in (0.001, 0.002, 0.005):
                    for reg in (0.03, 0.1):
                        out.append({**paper, "embedding_dim": d, "epochs": ep, "lr": lr, "reg": reg})
    elif m == "BPR-MF":
        d0, lr0 = paper["embedding_dim"], paper["lr"]
        for d in sorted({max(8, d0 // 2), d0, min(512, d0 * 2)}):
            for lr in (lr0 / 2, lr0, lr0 * 2):
                for ep in (80, 200, 400):
                    out.append({**paper, "embedding_dim": d, "lr": lr, "epochs": ep})
    elif m == "MultVAE":
        d0 = paper["latent_dim"]
        for d in sorted({max(8, d0 // 2), d0, min(512, d0 * 2)}):
            for ep in (80, 200, 400):
                out.append({**paper, "latent_dim": d, "epochs": ep})
    return out


def setup(category):
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v6.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data = {**config["data"], "main_category": category, "max_records_main": 100000000,
            "required_files": [f"{category}.jsonl"]}
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / f"select_v13_out_{category}").resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {"fingerprint": f"select_v13_{category}", "experiment": exp,
                "data": {**data, "resolved_mode": "local", "resolved_dir": str(data_dir)},
                "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
                "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir)}
    rp = PACKAGE_ROOT / "logs" / f"select_v13_resolved_{category}.json"
    rp.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    os.environ.update({"SAUIR_CONFIG_PATH": str(rp), "SAUIR_OUTPUT_DIR": str(out_dir), "SAUIR_DATA_DIR": str(data_dir),
                       "SAUIR_SBERT_NAME": str(model_path), "SAUIR_DEPENDENCY_OUTPUTS_JSON": "{}", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str((PACKAGE_ROOT / config["cache"]["hf_home"]).resolve()),
                       "SENTENCE_TRANSFORMERS_HOME": str((PACKAGE_ROOT / config["cache"]["sentence_transformers_home"]).resolve())})


def paper_configs(path):
    c = json.loads((PACKAGE_ROOT / path).read_text(encoding="utf-8"))
    g = next(e for e in c["experiments"] if e.get("enabled") and e.get("world_mode") == "global_sparse")
    return {m: dict(g["modern_baseline_configs"][m]) for m in METHODS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--paper-config", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    paper = paper_configs(args.paper_config)
    setup(args.category)
    from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
    from q2_suite import train_any
    ctx = Q2Context(); state = prepare_all_beauty(ctx); core = ctx.core
    assert state.get("category") == args.category, "main-category patch not applied"
    users = sorted(state["train"].user_id.astype(str).unique())
    ui = {v: i for i, v in enumerate(users)}; ii = {v: i for i, v in enumerate(state["pool"])}
    val = state["validation"]; ratios = [int(r) for r in core.RATIOS]; n_items = len(state["pool"])
    assert sorted(ratios) == [10, 30, 50, 70, 100], ratios
    print(f"category={args.category} train_users={len(users)} pool_items={n_items} validation={len(val)}", flush=True)
    rows, seen = [], {}

    def score(m, cfg, tag):
        k = key_of(m, cfg)
        if k in seen:
            return seen[k]
        t0 = time.time(); per = {}
        for r in ratios:
            ue, ie = train_any(core, m, state["sparse"][r], ui, ii, cfg, 2026)
            per[r] = float(core.pd.DataFrame(evaluate_embedding_model_with_state(
                core, state, val, ue, ie, ui, ii, r, m, "fixed-candidate"))["NDCG@10"].mean())
        per["avg"] = sum(per[r] for r in ratios) / len(ratios)
        seen[k] = per
        rows.append({"method": m, "tag": tag, "config": json.dumps(cfg, sort_keys=True), "avg_ndcg10": per["avg"],
                     **{f"ndcg10_r{r}": per[r] for r in ratios}, "seconds": round(time.time() - t0, 1)})
        print(f"{m} [{tag}] {cfg} -> avg={per['avg']:.4f} " + " ".join(f"r{r}={per[r]:.4f}" for r in ratios)
              + f" ({time.time() - t0:.0f}s)", flush=True)
        return per

    space = json.loads((PACKAGE_ROOT / "scripts" / "v6_search_space.json").read_text(encoding="utf-8"))
    selected = {}
    for m in METHODS:
        base = [x["config"] for x in space if x["method"] == m]
        if m == "GF-CF":
            base = [c for c in base if c["rank"] <= n_items - 1]
        todo = [("paper", paper[m])] + [("base", c) for c in base] + [("new", c) for c in new_grid(m, paper[m])]
        if args.smoke:
            todo = todo[:1]
        for tag, cfg in todo:
            score(m, cfg, tag)
        mine = lambda: [(json.loads(k.split("|", 1)[1]), v) for k, v in seen.items() if k.split("|", 1)[0] == m]
        objectives = ["avg"] + ratios
        notes = []
        if not args.smoke and m in SIZE_KEY:
            for obj in objectives:
                for p, cap in ((SIZE_KEY[m], 512), ("epochs", 800)):
                    while True:
                        best, bs = max(mine(), key=lambda t: t[1][obj])
                        tried = sorted({c[p] for c, _ in mine() if p in c})
                        if p not in best or best[p] != tried[-1] or best[p] * 2 > cap:
                            break
                        trial = {**best, p: best[p] * 2}
                        if key_of(m, trial) in seen:
                            break
                        s = score(m, trial, f"edge_{obj}_{p}")
                        if s[obj] - bs[obj] >= MIN_GAIN:
                            notes.append(f"{obj}: {p}={trial[p]} accepted (+{s[obj] - bs[obj]:.4f})")
                        else:
                            notes.append(f"{obj}: {p}={trial[p]} gained {s[obj] - bs[obj]:+.4f}, stop"); break
        sel = {"paper": {"config": paper[m], "scores": seen[key_of(m, paper[m])]}}
        for obj in objectives:
            # ties: keep the first setting evaluated (the paper's configuration comes first)
            best, bs = max(mine(), key=lambda t: t[1][obj])
            sel[f"best_{obj}"] = {"config": best, "scores": bs}
        sel["settings_tried"] = len(mine()); sel["edge_notes"] = notes
        selected[m] = sel
        print(f"==> {m}: avg-best {sel['best_avg']['config']} ({sel['best_avg']['scores']['avg']:.4f}); "
              + "; ".join(f"r{r}-best {sel[f'best_{r}']['config']} ({sel[f'best_{r}']['scores'][r]:.4f})" for r in ratios), flush=True)
        if not args.smoke and m in TRAINED:
            for name in ("paper", "best_avg", "best_10"):
                for ep in CURVE_EPOCHS:
                    score(m, {**selected[m][name]["config"], "epochs": ep}, f"curve_{name}")

    out = PACKAGE_ROOT / "logs" / ("v13_smoke" if args.smoke else "v13"); out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.category}_selected.json").write_text(json.dumps(selected, indent=2, default=str), encoding="utf-8")
    with open(out / f"{args.category}_grid.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("SAVED:", out, "settings:", len(rows), flush=True)


if __name__ == "__main__":
    main()
