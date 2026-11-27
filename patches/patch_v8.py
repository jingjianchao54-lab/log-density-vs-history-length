#!/usr/bin/env python3
"""SAUIR v8 code patch (additive; existing world modes and operations behave exactly as before).

1. src/q2_common.py: new world_mode "target_only". Only the evaluated test users are truncated to the
   retention ratio; every other user (validation users and users excluded from evaluation) keeps the full
   training history. All methods, including the trained baselines, are then built from that log.
2. src/q2_suite.py: new operation "tie_diagnostics" (no training). For the six non-trained methods it records,
   per test user and ratio, the rank of the held-out item, how many candidates share its score, the expected
   Hit@10/NDCG@10 under uniformly random tie-breaking, item coverage per ratio, and SAUIR-Hybrid with fusion
   weights re-selected separately at every ratio on the validation users.
Backups: src/q2_common.py.bak_v8 and src/q2_suite.py.bak_v8 (written once, never overwritten).
"""
import shutil
import sys
from pathlib import Path

root = Path("src")
for name in ("q2_common.py", "q2_suite.py"):
    bak = root / (name + ".bak_v8")
    if not bak.exists():
        shutil.copy2(root / name, bak)

# ---------------------------------------------------------------- q2_common.py
p = root / "q2_common.py"
s = p.read_text(encoding="utf-8")
if 'world_mode == "target_only"' not in s:
    a1 = '    if world_mode not in {"user_only", "global_sparse"}:'
    a2 = '    full_model = core.build_global_models(train, pool, ctx.sbert_model)\n    if world_mode == "global_sparse":'
    if s.count(a1) != 1 or s.count(a2) != 1:
        sys.exit("q2_common.py: anchors not found exactly once; nothing changed")
    s = s.replace(a1, '    if world_mode not in {"user_only", "global_sparse", "target_only"}:')
    s = s.replace(a2, '''    if world_mode == "target_only":
        # v8: only the evaluated test users are truncated; every other user keeps the full history.
        targets = set(final.user_id.astype(str))
        is_target = train.user_id.astype(str).isin(targets)
        keys = ["user_id", "date", "source_row"]
        sparse_sets = {
            ratio: core.pd.concat([train[~is_target], frame[frame.user_id.astype(str).isin(targets)]],
                                  ignore_index=True).sort_values(keys, kind="mergesort").reset_index(drop=True)
            for ratio, frame in sparse_sets.items()
        }
    full_model = core.build_global_models(train, pool, ctx.sbert_model)
    if world_mode in {"global_sparse", "target_only"}:''')
    p.write_text(s, encoding="utf-8")
    print("patched q2_common.py (target_only)")
else:
    print("q2_common.py already patched")

# ---------------------------------------------------------------- q2_suite.py
p = root / "q2_suite.py"
s = p.read_text(encoding="utf-8")
if "def tie_diagnostics" not in s:
    a3 = "OPERATIONS = {\n"
    a4 = '    "robustness_claim_gate": robustness_claim_gate,\n}'
    if s.count(a3) != 1 or s.count(a4) != 1:
        sys.exit("q2_suite.py: anchors not found exactly once; nothing changed")
    func = '''def tie_diagnostics(ctx: Q2Context) -> None:
    """v8: tie-breaking, item coverage, and per-ratio fusion weights (non-trained methods only)."""
    state = prepare_all_beauty(ctx)
    core = ctx.core
    np, pd = core.np, core.pd
    rows = []
    for ratio in core.RATIOS:
        for r in state["final"].itertuples():
            items, s = state["cache"][(ratio, str(r.user_id))]
            items = np.asarray(items, dtype=str)
            truth = str(r.true_item)
            ti = int(np.where(items == truth)[0][0])
            for method in core.METHODS:
                sc = np.asarray(core.score_method(method, s, state["alpha"], state["weights"]), dtype=float)
                st = sc[ti]
                tied_mask = np.abs(sc - st) <= 1e-12
                above = int((sc > st + 1e-12).sum())
                tied = int(tied_mask.sum()) - 1
                pos = above + 1 + np.arange(tied + 1)
                hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, sc), truth)
                rows.append({
                    "ratio": ratio, "user_id": str(r.user_id), "method": method,
                    "constant_scores": bool(np.ptp(sc) < 1e-12), "above": above, "tied_others": tied,
                    "tied_with_smaller_id": int((items[tied_mask] < truth).sum()),
                    "Hit@10_id_ties": hit, "NDCG@10_id_ties": ndcg,
                    "Hit@10_random_ties": float(np.mean(pos <= 10)),
                    "NDCG@10_random_ties": float(np.mean(np.where(pos <= 10, 1.0 / np.log2(pos + 1), 0.0))),
                })
    ctx.save_csv(pd.DataFrame(rows), "tie_diagnostics_per_user.csv")

    pool = set(state["pool"])
    truths = set(state["final"].true_item.astype(str))
    cov = []
    for ratio, frame in sorted(state["sparse"].items()):
        seen = set(frame.item_id.astype(str))
        cov.append({"ratio": ratio, "interactions": int(len(frame)), "pool_items": len(pool),
                    "pool_items_with_retained_interaction": len(pool & seen),
                    "test_items": len(truths), "test_items_with_retained_interaction": len(truths & seen)})
    ctx.save_csv(pd.DataFrame(cov), "item_coverage.csv")

    grid = []
    for sem in np.arange(.3, .81, .1):
        for cf in np.arange(0, .41, .1):
            pop = round(1 - sem - cf, 10)
            if 0 <= pop <= .5:
                grid.append((round(float(sem), 1), round(float(cf), 1), pop))
    def ndcg_at(frame, ratio, w):
        out = []
        for r in frame.itertuples():
            items, s = state["cache"][(ratio, str(r.user_id))]
            final = w[0] * s["sbert"] + w[1] * s["cf"] + w[2] * s["pop"]
            out.append(core.metrics_at_10(core.rank_items(items, final), str(r.true_item)))
        return out
    per_ratio, test_rows = [], []
    for ratio in core.RATIOS:
        scored = []
        for w in grid:
            v = ndcg_at(state["validation"], ratio, w)
            scored.append((np.mean([x[2] for x in v]), np.mean([x[0] for x in v]), w))
        best = sorted(scored, key=lambda t: (t[0], t[1]), reverse=True)[0]
        per_ratio.append({"ratio": ratio, "semantic": best[2][0], "cf": best[2][1], "popularity": best[2][2],
                          "validation_NDCG@10": float(best[0])})
        for r, (hit, mrr, ndcg) in zip(state["final"].itertuples(), ndcg_at(state["final"], ratio, best[2])):
            test_rows.append({"ratio": ratio, "user_id": str(r.user_id), "method": "SAUIR-Hybrid (per-ratio weights)",
                              "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
    ctx.save_csv(pd.DataFrame(per_ratio), "per_ratio_weights.csv")
    ctx.save_csv(pd.DataFrame(test_rows), "per_ratio_hybrid_per_user.csv")
    write_json(ctx.output / "tie_diagnostics_meta.json", {
        "world_mode": state["world_mode"], "category": state.get("category", "All_Beauty"),
        "alpha": float(state["alpha"]), "weights": {k: float(v) for k, v in state["weights"].items()},
        "test_users": int(len(state["final"])), "validation_users": int(len(state["validation"])),
    })


'''
    s = s.replace(a3, func + a3)
    s = s.replace(a4, '    "robustness_claim_gate": robustness_claim_gate,\n    "tie_diagnostics": tie_diagnostics,\n}')
    p.write_text(s, encoding="utf-8")
    print("patched q2_suite.py (tie_diagnostics)")
else:
    print("q2_suite.py already patched")
