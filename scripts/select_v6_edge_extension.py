#!/usr/bin/env python3
"""Edge extension for the v6 (average-over-ratios) baseline selection.

Reads logs/selected_baseline_hyperparams_v6.json. For every parameter whose selected
value sits on the edge of its grid, it tries one step further out in that direction
(same objective: validation NDCG@10 averaged over the five retention ratios). If the
step improves the score it is accepted and the next step is tried (at most 3 steps per
parameter). Natural bounds are never crossed (e.g. GF-CF alpha >= 0, Turbo-CF alpha in [0,1],
MultVAE beta <= 1). Results:
  logs/selected_baseline_hyperparams_v6_final.json   (final configs, all evaluations)
  logs/select_v6_edge.csv                              (every evaluated configuration)
Usage (from the project root):  python scripts/select_v6_edge_extension.py 2>&1 | tee logs/select_v6_edge.log
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_baseline_hyperparams_avg as base   # reuses GRIDS and the environment setup

PACKAGE_ROOT = base.PACKAGE_ROOT

# one step outward: (step_up, step_down, lower_bound, upper_bound); multiplicative unless noted
STEPS = {
    "embedding_dim": (lambda v: v * 2, lambda v: v // 2, 8, 512),
    "latent_dim":    (lambda v: v * 2, lambda v: v // 2, 8, 512),
    "lr":            (lambda v: v * 2, lambda v: v / 2, 1e-5, 0.1),
    "reg":           (lambda v: v * 10, lambda v: v / 10, 1e-7, 1e-1),
    "lam":           (lambda v: v * 5, lambda v: v / 2, 0.01, 1e5),
    "rank":          (lambda v: v * 2, lambda v: v // 2, 8, 1024),
    "alpha":         (lambda v: round(v + 0.1, 3), lambda v: round(v - 0.05, 3), 0.0, 1.0),
    "beta":          (lambda v: round(v + 0.2, 3), lambda v: round(v / 2, 3), 0.01, 1.0),
    "s":             (lambda v: round(v + 0.2, 3), lambda v: round(v - 0.2, 3), 0.1, 2.0),
}


def setup():
    import os
    config = json.loads((PACKAGE_ROOT / "configs" / "server_config_v5.json").read_text(encoding="utf-8"))
    exp = next(e for e in config["experiments"] if e["id"] == "q2_baseline_fairness_full_ranking")
    data_dir = (PACKAGE_ROOT / config["data"]["local_dir"]).resolve()
    model_path = (PACKAGE_ROOT / config["model"]["offline_path"]).resolve()
    out_dir = (PACKAGE_ROOT / "logs" / "select_v6_edge_out").resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {"fingerprint": "select_v6_edge", "experiment": exp,
                "data": {**config["data"], "resolved_mode": "local", "resolved_dir": str(data_dir)},
                "model": {**config["model"], "resolved_mode": "offline", "resolved_name_or_path": str(model_path)},
                "cache": config["cache"], "dependencies": {}, "artifacts_dir": str(out_dir)}
    rp = PACKAGE_ROOT / "logs" / "select_v6_edge_resolved.json"; rp.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    os.environ.update({"SAUIR_CONFIG_PATH": str(rp), "SAUIR_OUTPUT_DIR": str(out_dir), "SAUIR_DATA_DIR": str(data_dir),
                       "SAUIR_SBERT_NAME": str(model_path), "SAUIR_DEPENDENCY_OUTPUTS_JSON": "{}", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "HF_HOME": str((PACKAGE_ROOT / config["cache"]["hf_home"]).resolve()),
                       "SENTENCE_TRANSFORMERS_HOME": str((PACKAGE_ROOT / config["cache"]["sentence_transformers_home"]).resolve())})


def main():
    setup()
    from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
    from q2_suite import train_any
    ctx = Q2Context(); state = prepare_all_beauty(ctx); core = ctx.core
    users = sorted(state["train"].user_id.astype(str).unique())
    ui = {v: i for i, v in enumerate(users)}; ii = {v: i for i, v in enumerate(state["pool"])}
    val = state["validation"]; ratios = list(core.RATIOS)
    rows, seen = [], {}

    def score(m, cfg):
        key = (m, json.dumps(cfg, sort_keys=True))
        if key in seen: return seen[key]
        per = {}
        for r in ratios:
            ue, ie = train_any(core, m, state["sparse"][r], ui, ii, cfg, 2026)
            per[r] = float(core.pd.DataFrame(evaluate_embedding_model_with_state(core, state, val, ue, ie, ui, ii, r, m, "fixed-candidate"))["NDCG@10"].mean())
        avg = sum(per.values()) / len(per); seen[key] = avg
        rows.append({"method": m, "config": json.dumps(cfg), "avg_ndcg10": avg, **{f"ndcg10_r{r}": v for r, v in per.items()}})
        print(f"{m} {cfg} -> avg NDCG@10={avg:.4f}", flush=True)
        return avg

    sel = json.loads((PACKAGE_ROOT / "logs" / "selected_baseline_hyperparams_v6.json").read_text(encoding="utf-8"))
    final = {}
    for m, info in sel.items():
        cfg, best = dict(info["config"]), info["avg_validation_ndcg10"]
        seen[(m, json.dumps(cfg, sort_keys=True))] = best
        grid = base.GRIDS[m]; notes = []
        for p in info.get("on_grid_edge", []):
            values = sorted({c[p] for c in grid})
            up = cfg[p] == values[-1]
            f_up, f_down, lo, hi = STEPS[p]
            for _ in range(3):
                nv = f_up(cfg[p]) if up else f_down(cfg[p])
                if nv < lo or nv > hi or nv == cfg[p]:
                    notes.append(f"{p}: stopped at natural bound {cfg[p]}"); break
                trial = dict(cfg); trial[p] = nv
                s = score(m, trial)
                if s > best:
                    cfg, best = trial, s
                else:
                    notes.append(f"{p}: {nv} did not improve ({s:.4f} <= {best:.4f})"); break
            else:
                notes.append(f"{p}: still improving after 3 steps, now {cfg[p]}")
        final[m] = {"config": cfg, "avg_validation_ndcg10": best, "edge_notes": notes}
        print(f"==> {m} FINAL {cfg} avg={best:.4f} | " + "; ".join(notes), flush=True)

    logs = PACKAGE_ROOT / "logs"
    (logs / "selected_baseline_hyperparams_v6_final.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    if rows:
        with open(logs / "select_v6_edge.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("SAVED:", logs / "selected_baseline_hyperparams_v6_final.json")


if __name__ == "__main__":
    main()
