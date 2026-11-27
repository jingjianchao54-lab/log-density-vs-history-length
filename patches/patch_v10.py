#!/usr/bin/env python3
"""SAUIR v10 code patch, applied on top of patch_v8 (additive; existing modes and outputs behave exactly as before).

1. src/q2_common.py
   - world_mode "target_fold": the test users are split into K folds by position in sorted user-id order
     (experiment keys target_folds, target_fold); only the users of fold k are truncated and evaluated, every
     other user (the other test folds included) keeps the full training history.
   - experiment key random_tie_metrics (default false): the trained / closed-form baselines additionally report
     Hit@10 and NDCG@10 expected under uniformly random tie-breaking (extra columns; the usual metrics unchanged).
2. src/q2_suite.py
   - experiment key matched_steps (default false): BPR-MF and LightGCN get as many gradient steps at every ratio
     as at full retention (epochs scaled by the ratio of mini-batches per epoch); other models unchanged.
Backups: src/q2_common.py.bak_v10 and src/q2_suite.py.bak_v10 (written once, never overwritten).
"""
import shutil
import sys
from pathlib import Path

root = Path("src")
for name in ("q2_common.py", "q2_suite.py"):
    bak = root / (name + ".bak_v10")
    if not bak.exists():
        shutil.copy2(root / name, bak)

def once(s, a, b, label):
    if s.count(a) != 1:
        sys.exit(f"{label}: anchor not found exactly once; nothing more changed")
    return s.replace(a, b)

# ---------------------------------------------------------------- q2_common.py
p = root / "q2_common.py"
s = p.read_text(encoding="utf-8")
if "target_fold" not in s:
    if 'world_mode == "target_only"' not in s:
        sys.exit("q2_common.py: patch_v8 has not been applied")
    s = once(s, '    if world_mode not in {"user_only", "global_sparse", "target_only"}:',
             '    if world_mode not in {"user_only", "global_sparse", "target_only", "target_fold"}:', "c1")
    s = once(s, '    if world_mode == "target_only":\n',
             '''    if world_mode == "target_fold":
        # v10: only the test users of one fold are truncated and evaluated; all other users keep full histories.
        n_folds = int(ctx.experiment["target_folds"]); fold = int(ctx.experiment["target_fold"])
        ordered_ids = sorted(final.user_id.astype(str))
        fold_users = {u for position, u in enumerate(ordered_ids) if position % n_folds == fold}
        final = final[final.user_id.astype(str).isin(fold_users)].copy()
    if world_mode in {"target_only", "target_fold"}:
''', "c2")
    s = once(s, '    if world_mode in {"global_sparse", "target_only"}:',
             '    if world_mode in {"global_sparse", "target_only", "target_fold"}:', "c3")
    s = once(s, '''    bind_prepared_runtime_state(core, state)
    return core.evaluate_embedding_model(
        test_df, user_emb, item_emb, user_index, item_index, ratio, method, protocol
    )''', '''    bind_prepared_runtime_state(core, state)
    rows = core.evaluate_embedding_model(
        test_df, user_emb, item_emb, user_index, item_index, ratio, method, protocol
    )
    if state.get("random_tie_metrics"):
        np = core.np
        seen = state["train"].groupby("user_id").item_id.apply(lambda x: set(map(str, x))).to_dict()
        for row_out, r in zip(rows, test_df.itertuples()):
            uid, truth = str(r.user_id), str(r.true_item)
            if protocol == "fixed-candidate":
                items = r.candidate_items.split("||")
            else:
                items = [x for x in state["model"]["pool"] if x not in seen.get(uid, set()) or x == truth]
            ids = np.array([item_index[x] for x in items])
            score = item_emb[ids].dot(user_emb[user_index[uid]])
            st = score[items.index(truth)]
            above = int((score > st).sum()); tied = int((score == st).sum()) - 1
            pos = above + 1 + np.arange(tied + 1)
            row_out["Hit@10_random_ties"] = float(np.mean(pos <= 10))
            row_out["NDCG@10_random_ties"] = float(np.mean(np.where(pos <= 10, 1.0 / np.log2(pos + 1), 0.0)))
            row_out["tied_others"] = tied
    return rows''', "c4")
    s = once(s, '''        "world_mode": world_mode,
''', '''        "world_mode": world_mode,
        "random_tie_metrics": bool(ctx.experiment.get("random_tie_metrics", False)),
''', "c5")
    p.write_text(s, encoding="utf-8")
    print("patched q2_common.py (target_fold, random_tie_metrics)")
else:
    print("q2_common.py already patched for v10")

# ---------------------------------------------------------------- q2_suite.py
p = root / "q2_suite.py"
s = p.read_text(encoding="utf-8")
if "def _steps_config" not in s:
    s = once(s, "def modern_baseline_results(", '''def _steps_config(ctx: Q2Context, state: dict[str, Any], model_name: str, model_config: dict[str, Any], ratio: int) -> dict[str, Any]:
    """v10: with matched_steps, BPR-MF and LightGCN take as many mini-batch steps at every ratio as at full retention."""
    if not ctx.experiment.get("matched_steps") or model_name not in {"BPR-MF", "LightGCN"}:
        return model_config
    full_batches = math.ceil(len(state["sparse"][100]) / 2048)
    ratio_batches = math.ceil(len(state["sparse"][ratio]) / 2048)
    cfg = dict(model_config)
    cfg["epochs"] = int(round(int(model_config["epochs"]) * full_batches / ratio_batches))
    return cfg


def modern_baseline_results(''', "s1")
    s = once(s, '''                model_config,
                seed + 1000 + model_offset * 100 + ratio_offset,''', '''                _steps_config(ctx, state, model_name, model_config, ratio),
                seed + 1000 + model_offset * 100 + ratio_offset,''', "s2")
    p.write_text(s, encoding="utf-8")
    print("patched q2_suite.py (matched_steps)")
else:
    print("q2_suite.py already patched for v10")
