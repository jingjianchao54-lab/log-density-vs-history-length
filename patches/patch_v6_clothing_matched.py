#!/usr/bin/env python3
"""Make the Clothing transfer use the matched-data protocol (world_mode=global_sparse).

Before: the Clothing item side (profiles, ItemCF, popularity) was built once from all
pre-test interactions, so only the scored user's history was truncated (asymmetric).
After (global_sparse only): at ratio r every Clothing user's history is truncated to its
most recent r share, and the item side is rebuilt from those retained interactions -
exactly as for All Beauty. With world_mode=user_only the old behaviour is unchanged.
Usage (from the project root):  python patch_v6_clothing_matched.py   (backs up src/q2_suite.py first)
"""
import shutil
from pathlib import Path

p = Path("src/q2_suite.py")
shutil.copy(p, p.with_suffix(".py.bak_v5"))
s = p.read_text(encoding="utf-8")

old1 = """        model = core.build_global_models(profiles[profiles.item_id.isin(pool)], pool, ctx.sbert_model)
        resources = {ratio: core.build_ratio_resource(sparse_sets[ratio], model, ctx.sbert_model) for ratio in core.RATIOS}
        cache = core.candidate_cache(candidates, resources, model)"""
new1 = """        prof_pool = profiles[profiles.item_id.isin(pool)].copy()
        model = core.build_global_models(prof_pool, pool, ctx.sbert_model)
        if str(ctx.experiment.get("world_mode", "user_only")) == "global_sparse":
            prof_sparse, _ = core.retained_histories(prof_pool)
            models = {r: (model if r == 100 else core.build_global_models(prof_sparse[r], pool, ctx.sbert_model))
                      for r in core.RATIOS}
        else:
            models = {r: model for r in core.RATIOS}
        resources = {ratio: core.build_ratio_resource(sparse_sets[ratio], models[ratio], ctx.sbert_model) for ratio in core.RATIOS}
        cache = {}
        for ratio in core.RATIOS:
            for crow in candidates.itertuples():
                citems = crow.candidate_items.split("||")
                cache[(ratio, str(crow.user_id))] = (citems, core.base_scores(crow.user_id, citems, resources[ratio], models[ratio]))"""
old2 = """                    scores = core.base_scores(uid, items, resource, model)"""
new2 = """                    scores = core.base_scores(uid, items, resource, models[ratio])"""
assert s.count(old1) == 1 and s.count(old2) == 1, "q2_suite.py does not match the expected v5 text; stop and tell Claude"
s = s.replace(old1, new1).replace(old2, new2)
p.write_text(s, encoding="utf-8")
print("patched", p)
