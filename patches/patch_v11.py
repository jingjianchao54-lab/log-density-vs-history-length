#!/usr/bin/env python3
"""SAUIR v11 code patch, applied on top of patch_v8 and patch_v10 (additive; existing modes behave exactly as before).

src/q2_common.py, prepare_all_beauty: two new world modes for the RQ3 follow-up analyses.
  - "target_fold_sub": as "target_fold" (the test users of fold k, by position in sorted user-id order, are truncated
    by recency and evaluated), but every other user keeps a uniformly random subset of max(1, ceil(q * n_u)) of their
    training interactions, q = experiment key other_fraction. The subset is drawn once per run (generator seeded with
    seed + 7919 + fold) and is the same at every ratio. q = 1 reproduces "target_fold".
  - "target_timecut": the test users are ordered by the date of their held-out review and split into contiguous folds
    (experiment keys target_folds, target_fold); the users of fold k are truncated by recency and evaluated, and every
    other user keeps only the interactions dated before the earliest held-out review in fold k.
  In both modes the item side, the collaborative models, and the text towers are rebuilt from the kept log at every
  ratio, including 100%. A diagnostics file v11_world_diagnostics.json is written to the output folder.
Backup: src/q2_common.py.bak_v11 (written once, never overwritten).
"""
import shutil
import sys
from pathlib import Path

root = Path("src")
p = root / "q2_common.py"
bak = root / "q2_common.py.bak_v11"
if not bak.exists():
    shutil.copy2(p, bak)
s = p.read_text(encoding="utf-8")

def once(s, a, b, label):
    if s.count(a) != 1:
        sys.exit(f"{label}: anchor not found exactly once; nothing more changed")
    return s.replace(a, b)

if "target_fold_sub" in s:
    print("q2_common.py already patched for v11")
    sys.exit(0)
if "target_fold" not in s:
    sys.exit("q2_common.py: patch_v10 has not been applied")

s = once(s, '    if world_mode not in {"user_only", "global_sparse", "target_only", "target_fold"}:',
         '    if world_mode not in {"user_only", "global_sparse", "target_only", "target_fold", "target_fold_sub", "target_timecut"}:', "c1")
s = once(s, '    if world_mode == "target_fold":\n',
         '''    v11_diag = {"world_mode": world_mode, "train_rows": int(len(train))}
    if world_mode == "target_timecut":
        # v11: folds of test users ordered by the date of the held-out review; others keep only earlier interactions.
        n_folds = int(ctx.experiment["target_folds"]); fold = int(ctx.experiment["target_fold"])
        held = test[["user_id", "date"]].copy(); held["user_id"] = held.user_id.astype(str)
        held = held[held.user_id.isin(set(final.user_id.astype(str)))].sort_values(["date", "user_id"], kind="mergesort")
        ordered_ids = list(held.user_id)
        size = len(ordered_ids)
        fold_users = set(ordered_ids[fold * size // n_folds:(fold + 1) * size // n_folds])
        final = final[final.user_id.astype(str).isin(fold_users)].copy()
        cut = held[held.user_id.isin(fold_users)].date.min()
        v11_diag.update({"cut_date": str(cut), "fold_users": len(fold_users),
                         "fold_heldout_last": str(held[held.user_id.isin(fold_users)].date.max())})
    if world_mode in {"target_fold", "target_fold_sub"}:
''', "c2")
s = once(s, '    if world_mode in {"target_only", "target_fold"}:\n',
         '    if world_mode in {"target_only", "target_fold", "target_fold_sub", "target_timecut"}:\n', "c3")
s = once(s, '''        sparse_sets = {
            ratio: core.pd.concat([train[~is_target], frame[frame.user_id.astype(str).isin(targets)]],
                                  ignore_index=True).sort_values(keys, kind="mergesort").reset_index(drop=True)
            for ratio, frame in sparse_sets.items()
        }
''', '''        others = train[~is_target]
        if world_mode == "target_fold_sub":
            q = float(ctx.experiment["other_fraction"])
            rng = core.np.random.default_rng(int(ctx.experiment["seed"]) + 7919 + int(ctx.experiment["target_fold"]))
            parts = []
            for _, group in others.sort_values(keys, kind="mergesort").groupby("user_id", sort=True):
                n = max(1, int(core.math.ceil(len(group) * q)))
                parts.append(group.iloc[sorted(rng.choice(len(group), size=n, replace=False))])
            others = core.pd.concat(parts, ignore_index=True)
            v11_diag.update({"other_fraction": q})
        if world_mode == "target_timecut":
            others = others[others.date < cut]
            v11_diag.update({"fold_rows_on_or_after_cut": {
                int(ratio): int((frame[frame.user_id.astype(str).isin(targets)].date >= cut).sum())
                for ratio, frame in sparse_sets.items()}})
        sparse_sets = {
            ratio: core.pd.concat([others, frame[frame.user_id.astype(str).isin(targets)]],
                                  ignore_index=True).sort_values(keys, kind="mergesort").reset_index(drop=True)
            for ratio, frame in sparse_sets.items()
        }
        v11_diag.update({"other_rows": int(len(others))})
''', "c4")
s = once(s, '''    full_model = core.build_global_models(train, pool, ctx.sbert_model)
    if world_mode in {"global_sparse", "target_only", "target_fold"}:
''', '''    full_model = core.build_global_models(train, pool, ctx.sbert_model)
    if world_mode in {"target_fold_sub", "target_timecut"}:
        # v11: the kept log differs from the training log at every ratio, 100% included.
        models = {ratio: core.build_global_models(sparse_sets[ratio], pool, ctx.sbert_model) for ratio in core.RATIOS}
    elif world_mode in {"global_sparse", "target_only", "target_fold"}:
''', "c5")
s = once(s, '''    else:
        models = {ratio: full_model for ratio in core.RATIOS}
    model = models[100] if 100 in models else full_model
''', '''    else:
        models = {ratio: full_model for ratio in core.RATIOS}
    v11_diag.update({"evaluated_users": int(len(final)),
                     "kept_rows": {int(r): int(len(f)) for r, f in sparse_sets.items()},
                     "kept_share": {int(r): float(len(f) / len(train)) for r, f in sparse_sets.items()},
                     "items_with_interaction": {int(r): int(f.item_id.nunique()) for r, f in sparse_sets.items()},
                     "pool_items": int(len(pool))})
    write_json(ctx.output / "v11_world_diagnostics.json", v11_diag)
    model = models[100] if 100 in models else full_model
''', "c6")
p.write_text(s, encoding="utf-8")
print("patched q2_common.py (target_fold_sub, target_timecut, v11 diagnostics)")
