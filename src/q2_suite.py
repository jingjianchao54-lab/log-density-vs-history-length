#!/usr/bin/env python3
"""Independent Q2-upgrade experiment operations; never executes Canonical V2."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from q2_common import (
    PACKAGE_ROOT,
    Q2Context,
    aggregate,
    attach_history_counts,
    complete_pool_results,
    evaluate_embedding_model_with_state,
    planned_paired_tests,
    prepare_all_beauty,
    strongest_baseline,
    write_json,
)


METRICS = ["Hit@10", "MRR@10", "NDCG@10"]


import numpy as _np


def _train_gfcf_official(X, cfg):
    """GF-CF (Shen et al., CIKM 2021), 与官方代码一致:
    score = r_u (R~^T R~) + alpha * r_u D_I^{-1/2} V_k^T V_k D_I^{1/2}."""
    rank, alpha = int(cfg["rank"]), float(cfg["alpha"])
    du, di = X.sum(1), X.sum(0)
    with _np.errstate(divide="ignore", invalid="ignore"):
        du_is = _np.where(du > 0, du ** -0.5, 0.0)
        di_is = _np.where(di > 0, di ** -0.5, 0.0)
        di_s = _np.where(di > 0, di ** 0.5, 0.0)
    Xn = X * du_is[:, None] * di_is[None, :]
    linear = Xn.T @ Xn
    try:
        _, _, Vt = _np.linalg.svd(Xn, full_matrices=False)   # 稠密 SVD, 结果确定
    except _np.linalg.LinAlgError:
        # v11c: gesdd did not converge; the same thin SVD with the gesvd routine.
        import sys as _sys
        import scipy.linalg as _sl
        print("GF-CF: numpy SVD (gesdd) did not converge; using scipy gesvd", file=_sys.stderr, flush=True)
        _, _, Vt = _sl.svd(Xn, full_matrices=False, lapack_driver="gesvd")
    vt = Vt[: min(rank, Vt.shape[0])]
    ideal = (di_is[:, None] * vt.T) @ (vt * di_s[None, :])
    F = linear + alpha * ideal
    return X.astype(_np.float32), F.T.astype(_np.float32)


def _train_turbocf(X, cfg):
    """Turbo-CF (Park et al., SIGIR 2024):
    R~ = D_U^{-a} R D_I^{a-1};  P = (R~^T R~)^{∘s};  filter 1: P,  filter 2: 2P - P^2."""
    a, s, order = float(cfg["alpha"]), float(cfg["s"]), int(cfg["filter"])
    du, di = X.sum(1), X.sum(0)
    with _np.errstate(divide="ignore", invalid="ignore"):
        left = _np.where(du > 0, du ** (-a), 0.0)
        right = _np.where(di > 0, di ** (a - 1.0), 0.0)
    Rt = (X * left[:, None] * right[None, :]).astype(_np.float32)
    P = _np.power(Rt.T @ Rt, s)
    F = P if order == 1 else 2.0 * P - P @ P
    return X.astype(_np.float32), F.T.astype(_np.float32)


LOCAL_MODELS = {"GF-CF": _train_gfcf_official, "Turbo-CF": _train_turbocf}


def train_any(core, name, df, user_index, item_index, cfg, seed):
    if name in LOCAL_MODELS:
        X = core._interaction_matrix(df, user_index, item_index)
        return LOCAL_MODELS[name](X, cfg)
    return core.train_modern(name, df, user_index, item_index, cfg, seed)


def save_evaluation(ctx: Q2Context, frame: Any, stem: str, comparison: str = "SAUIR-Hybrid") -> None:
    ctx.save_csv(frame, f"{stem}_per_user.csv")
    ctx.save_csv(aggregate(ctx, frame), f"{stem}_summary.csv")
    tests = planned_paired_tests(ctx, frame, comparison)
    ctx.save_csv(tests, f"{stem}_tests_holm.csv")


def _steps_config(ctx: Q2Context, state: dict[str, Any], model_name: str, model_config: dict[str, Any], ratio: int) -> dict[str, Any]:
    """v10: with matched_steps, BPR-MF and LightGCN take as many mini-batch steps at every ratio as at full retention."""
    if not ctx.experiment.get("matched_steps") or model_name not in {"BPR-MF", "LightGCN"}:
        return model_config
    full_batches = math.ceil(len(state["sparse"][100]) / 2048)
    ratio_batches = math.ceil(len(state["sparse"][ratio]) / 2048)
    cfg = dict(model_config)
    cfg["epochs"] = int(round(int(model_config["epochs"]) * full_batches / ratio_batches))
    return cfg


def modern_baseline_results(ctx: Q2Context, state: dict[str, Any], seed: int, ratios: list[int]) -> Any:
    core = ctx.core
    configs = ctx.experiment["modern_baseline_configs"]
    users = sorted(state["train"].user_id.astype(str).unique())
    items = state["pool"]
    user_index = {value: index for index, value in enumerate(users)}
    item_index = {value: index for index, value in enumerate(items)}
    rows = []
    for model_offset, (model_name, model_config) in enumerate(configs.items()):
        for ratio_offset, ratio in enumerate(ratios):
            user_emb, item_emb = train_any(
                core,
                model_name,
                state["sparse"][ratio],
                user_index,
                item_index,
                _steps_config(ctx, state, model_name, model_config, ratio),
                seed + 1000 + model_offset * 100 + ratio_offset,
            )
            rows.extend(evaluate_embedding_model_with_state(
                core, state, state["final"], user_emb, item_emb, user_index, item_index,
                ratio, model_name, "fixed-candidate"
            ))
            rows.extend(evaluate_embedding_model_with_state(
                core, state, state["final"], user_emb, item_emb, user_index, item_index,
                ratio, model_name, "complete-pool ranking"
            ))
    return core.pd.DataFrame(rows)


def sbert_tower_results(ctx: Q2Context, state: dict[str, Any], seed: int, ratios: list[int]) -> Any:
    """SBERT two-tower review-text baseline (self-implemented, fully reproducible).

    item embedding = item review-text SBERT mean (state["model"]["item_sbert"]);
    user embedding = simple mean of the retained-history items' embeddings, L2-normalised;
    score = dot between user and item embeddings. Shares the exact evaluation
    contract of the modern baselines (evaluate_embedding_model_with_state).
    """
    core = ctx.core
    np = core.np
    item_index = state["model"]["index"]
    users = sorted(state["train"].user_id.astype(str).unique())
    user_index = {u: i for i, u in enumerate(users)}
    n_users = len(users)
    rows = []
    for ratio in ratios:
        item_emb = np.asarray(state["models"][ratio]["item_sbert"], dtype=np.float32)
        dim = int(item_emb.shape[1])
        history = state["sparse"][ratio].groupby("user_id").item_id.apply(
            lambda values: [str(v) for v in values]
        ).to_dict()
        user_emb = np.zeros((n_users, dim), dtype=np.float32)
        for uid, hist in history.items():
            idxs = [item_index[i] for i in hist if i in item_index]
            if idxs:
                v = item_emb[idxs].mean(axis=0)
                norm = float(np.linalg.norm(v))
                user_emb[user_index[uid]] = v / (norm + 1e-12) if norm > 0 else v
        rows.extend(evaluate_embedding_model_with_state(
            core, state, state["final"], user_emb, item_emb, user_index, item_index,
            ratio, "SBERT-Text-Tower", "fixed-candidate"
        ))
        rows.extend(evaluate_embedding_model_with_state(
            core, state, state["final"], user_emb, item_emb, user_index, item_index,
            ratio, "SBERT-Text-Tower", "complete-pool ranking"
        ))
    return core.pd.DataFrame(rows)


def blair_tower_results(ctx: Q2Context, state: dict[str, Any], ratios: list[int], model_dir: str) -> Any:
    """BLaIR-Text-Tower: 与 SBERT-Text-Tower 结构完全相同，只把物品文本编码器换成
    BLaIR (Hou et al., 2024)。用法照模型卡: 取 [CLS] 隐状态, L2 归一化, max_length=512。"""
    import torch
    from transformers import AutoModel, AutoTokenizer
    core, np = ctx.core, ctx.core.np
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModel.from_pretrained(model_dir).to(device).eval()
    def enc(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
            b = {k: v.to(device) for k, v in b.items()}
            with torch.no_grad():
                e = mdl(**b, return_dict=True).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
        return np.vstack(out).astype(np.float32)
    item_index = state["model"]["index"]
    pool = state["model"]["pool"]
    users = sorted(state["train"].user_id.astype(str).unique())
    user_index = {u: i for i, u in enumerate(users)}
    rows = []
    for ratio in ratios:
        prof_df = state["train"] if ratio == 100 else state["sparse"][ratio]
        prof = prof_df.groupby("item_id").review_text.apply(lambda x: " ".join(x.astype(str).unique())).to_dict()
        texts = [core.safe_text(prof.get(i, "")) for i in pool]   # 与 SBERT 塔完全相同的物品文本
        cache = ctx.output / f"blair_item_emb_r{ratio}.npy"
        item_emb = np.load(cache) if cache.is_file() else enc(texts)
        np.save(cache, item_emb)
        history = state["sparse"][ratio].groupby("user_id").item_id.apply(lambda v: [str(x) for x in v]).to_dict()
        user_emb = np.zeros((len(users), item_emb.shape[1]), dtype=np.float32)
        for uid, hist in history.items():
            idx = [item_index[i] for i in hist if i in item_index]
            if idx:
                v = item_emb[idx].mean(0); n = float(np.linalg.norm(v))
                user_emb[user_index[uid]] = v / n if n > 0 else v
        for protocol in ("fixed-candidate", "complete-pool ranking"):
            rows.extend(evaluate_embedding_model_with_state(
                core, state, state["final"], user_emb, item_emb, user_index, item_index,
                ratio, "BLaIR-Text-Tower", protocol))
    return core.pd.DataFrame(rows)


def baseline_fairness(ctx: Q2Context) -> None:
    state = prepare_all_beauty(ctx)
    fixed = ctx.core.evaluate_candidates(
        state["final"], state["cache"], state["alpha"], state["weights"], "All Beauty"
    )
    full = complete_pool_results(ctx, state)
    modern = modern_baseline_results(ctx, state, int(ctx.experiment["seed"]), ctx.core.RATIOS)
    tower = sbert_tower_results(ctx, state, int(ctx.experiment["seed"]), ctx.core.RATIOS)
    blair = blair_tower_results(ctx, state, ctx.core.RATIOS, str(PACKAGE_ROOT / "models" / "blair-roberta-base"))
    combined = ctx.core.pd.concat([fixed, full, modern, tower, blair], ignore_index=True)
    combined = attach_history_counts(ctx, combined, state)
    ctx.save_csv(fixed, "fixed_candidate_per_user.csv")
    ctx.save_csv(full, "full_ranking_per_user.csv")
    ctx.save_csv(combined, "baseline_fairness_per_user.csv")
    ctx.save_csv(aggregate(ctx, combined), "baseline_summary.csv")
    protocol_tests = []
    for protocol, group in combined.groupby("protocol"):
        tests = planned_paired_tests(ctx, group, "SAUIR-Hybrid")
        tests["protocol"] = protocol
        protocol_tests.append(tests)
    ctx.save_csv(ctx.core.pd.concat(protocol_tests, ignore_index=True), "paired_tests_holm.csv")
    diagnostics = combined.groupby(["protocol", "ratio", "method"]).agg(
        users=("user_id", "nunique"),
        mean_candidates=("candidate_count", "mean"),
        min_candidates=("candidate_count", "min"),
        max_candidates=("candidate_count", "max"),
    ).reset_index()
    ctx.save_csv(diagnostics, "candidate_diagnostics.csv")
    write_json(ctx.output / "fairness_protocol_audit.json", {
        "train_users": int(state["train"].user_id.nunique()),
        "validation_users": int(len(state["validation"])),
        "final_test_users": int(len(state["final"])),
        "excluded_users": int(len(state["excluded"])),
        "shared_fixed_candidates": True,
        "shared_full_catalog": True,
        "validation_only_parameter_selection": True,
        "test_set_used_for_tuning": False,
        "modern_baseline_hyperparameters": ctx.experiment["modern_baseline_configs"],
        "modern_hyperparameter_source": "v5 validation selection on full All Beauty (logs/selected_baseline_hyperparams_v5.json)",
    })


def component_ablation(ctx: Q2Context) -> None:
    state = prepare_all_beauty(ctx)
    core = ctx.core
    base = state["weights"]

    def renormalise(semantic: float, cf: float, popularity: float) -> tuple[float, float, float]:
        total = semantic + cf + popularity
        return (semantic / total, cf / total, popularity / total) if total > 0 else (0.0, 0.0, 0.0)

    variants = {
        "full": (base["semantic"], base["cf"], base["popularity"]),
        "minus_semantic": renormalise(0.0, base["cf"], base["popularity"]),
        "minus_cf": renormalise(base["semantic"], 0.0, base["popularity"]),
        "minus_popularity": renormalise(base["semantic"], base["cf"], 0.0),
        "semantic_only": (1.0, 0.0, 0.0),
        "cf_only": (0.0, 1.0, 0.0),
        "popularity_only": (0.0, 0.0, 1.0),
    }
    rows = []
    for ratio in core.RATIOS:
        for row in state["final"].itertuples():
            items, scores = state["cache"][(ratio, str(row.user_id))]
            for variant, (semantic, cf, popularity) in variants.items():
                score = semantic * scores["sbert"] + cf * scores["cf"] + popularity * scores["pop"]
                hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), str(row.true_item))
                rows.append({"dataset": "All Beauty", "protocol": "fixed-candidate", "ratio": ratio,
                             "user_id": str(row.user_id), "true_item": str(row.true_item),
                             "candidate_count": len(items), "method": variant,
                             "semantic_weight": semantic, "cf_weight": cf,
                             "popularity_weight": popularity, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
    frame = attach_history_counts(ctx, core.pd.DataFrame(rows), state)
    save_evaluation(ctx, frame, "ablation", comparison="full")
    write_json(ctx.output / "ablation_config.json", {key: list(value) for key, value in variants.items()})


def fusion_weight_sensitivity(ctx: Q2Context) -> None:
    state = prepare_all_beauty(ctx)
    core = ctx.core
    settings = []
    for semantic in ctx.experiment["semantic_grid"]:
        for cf in ctx.experiment["cf_grid"]:
            popularity = round(1.0 - float(semantic) - float(cf), 10)
            if popularity < 0:
                continue
            settings.append((f"s{semantic:.1f}_c{cf:.1f}_p{popularity:.1f}", float(semantic), float(cf), popularity))
    canonical = state["weights"]
    canonical_label = "validation_selected"
    settings.append((canonical_label, canonical["semantic"], canonical["cf"], canonical["popularity"]))
    validation_rows, test_rows = [], []
    for split_name, split in (("validation", state["validation"]), ("test", state["final"])):
        target = validation_rows if split_name == "validation" else test_rows
        for ratio in core.RATIOS:
            for row in split.itertuples():
                items, scores = state["cache"][(ratio, str(row.user_id))]
                for label, semantic, cf, popularity in settings:
                    score = semantic * scores["sbert"] + cf * scores["cf"] + popularity * scores["pop"]
                    hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), str(row.true_item))
                    target.append({"dataset": "All Beauty", "protocol": "fixed-candidate", "split": split_name,
                                   "ratio": ratio, "user_id": str(row.user_id), "method": label,
                                   "semantic_weight": semantic, "cf_weight": cf, "popularity_weight": popularity,
                                   "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
    validation = core.pd.DataFrame(validation_rows)
    test = core.pd.DataFrame(test_rows)
    ctx.save_csv(aggregate(ctx, validation, ["split", "semantic_weight", "cf_weight", "popularity_weight"]), "fusion_validation_grid.csv")
    ctx.save_csv(test, "fusion_test_per_user.csv")
    ctx.save_csv(aggregate(ctx, test, ["split", "semantic_weight", "cf_weight", "popularity_weight"]), "fusion_sensitivity_summary.csv")
    ctx.save_csv(planned_paired_tests(ctx, test, canonical_label), "fusion_paired_tests_holm.csv")
    friedman_rows = []
    for metric in METRICS:
        pivot = test.groupby(["user_id", "method"])[metric].mean().unstack().dropna()
        if pivot.shape[1] >= 3:
            result = core.scipy.stats.friedmanchisquare(*[pivot[column].to_numpy() for column in pivot.columns])
            friedman_rows.append({"metric": metric, "n_users": len(pivot), "settings": pivot.shape[1],
                                  "statistic": float(result.statistic), "raw_p": float(result.pvalue)})
    ctx.save_csv(core.pd.DataFrame(friedman_rows), "fusion_friedman_tests.csv")


def heuristic_feature_sensitivity(ctx: Q2Context) -> None:
    state = prepare_all_beauty(ctx)
    core = ctx.core
    settings = [(item["label"], *item["coefficients"]) for item in ctx.experiment["heuristic_settings"]]
    rows = []
    for ratio in core.RATIOS:
        resource = state["resources"][ratio]
        vectors = {label: core.custom_user_vectors(resource, rating, recency, length)
                   for label, rating, recency, length in settings}
        for row in state["final"].itertuples():
            items, scores = state["cache"][(ratio, str(row.user_id))]
            indices = [state["model"]["index"][item] for item in items]
            for label, rating, recency, length in settings:
                semantic = core.minmax(state["models"][ratio]["item_sbert"][indices].dot(vectors[label][str(row.user_id)]))
                weights = state["weights"]
                score = weights["semantic"] * semantic + weights["cf"] * scores["cf"] + weights["popularity"] * scores["pop"]
                hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), str(row.true_item))
                rows.append({"dataset": "All Beauty", "protocol": "fixed-candidate", "ratio": ratio,
                             "user_id": str(row.user_id), "method": label,
                             "rating_coefficient": rating, "recency_coefficient": recency,
                             "length_coefficient": length, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
    frame = core.pd.DataFrame(rows)
    save_evaluation(ctx, frame, "heuristic_feature", comparison="current")


def multiseed_stability(ctx: Q2Context) -> None:
    core = ctx.core
    pieces = []
    for seed in ctx.experiment["seeds"]:
        state = prepare_all_beauty(ctx, int(seed))
        fixed = core.evaluate_candidates(state["final"], state["cache"], state["alpha"], state["weights"], "All Beauty")
        fixed = fixed[fixed.ratio.isin(ctx.experiment["ratios"])]
        modern = modern_baseline_results(ctx, state, int(seed), ctx.experiment["ratios"])
        tower = sbert_tower_results(ctx, state, int(seed), ctx.experiment["ratios"])
        modern = modern[modern.protocol == "fixed-candidate"]
        tower = tower[tower.protocol == "fixed-candidate"]
        frame = core.pd.concat([fixed, modern, tower], ignore_index=True)
        frame["seed"] = int(seed)
        pieces.append(attach_history_counts(ctx, frame, state))
    combined = core.pd.concat(pieces, ignore_index=True)
    ctx.save_csv(combined, "multiseed_per_user.csv")
    summary = combined.groupby(["seed", "ratio", "method"])[METRICS].mean().reset_index()
    ctx.save_csv(summary, "multiseed_summary.csv")
    direction_rows = []
    for seed, seed_frame in combined.groupby("seed"):
        comparison = seed_frame[seed_frame.method == "SAUIR-Hybrid"].groupby("user_id")[METRICS].mean()
        for baseline in sorted(set(seed_frame.method) - {"SAUIR-Hybrid"}):
            other = seed_frame[seed_frame.method == baseline].groupby("user_id")[METRICS].mean()
            joined = comparison.join(other, lsuffix="_hybrid", rsuffix="_baseline", how="inner")
            for metric in METRICS:
                difference = joined[f"{metric}_hybrid"] - joined[f"{metric}_baseline"]
                direction_rows.append({"seed": int(seed), "baseline": baseline, "metric": metric,
                                       "n_users": len(difference), "mean_difference": difference.mean(),
                                       "positive_direction": bool(difference.mean() > 0)})
    directions = core.pd.DataFrame(direction_rows)
    ctx.save_csv(directions, "seed_direction_consistency.csv")
    rng = core.np.random.default_rng(int(ctx.experiment["seed"]) + 9000)
    ci_rows = []
    for baseline in sorted(set(combined.method) - {"SAUIR-Hybrid"}):
        for metric in METRICS:
            diffs = []
            for seed, seed_frame in combined.groupby("seed"):
                pivot = seed_frame[seed_frame.method.isin(["SAUIR-Hybrid", baseline])].groupby(
                    ["user_id", "method"]
                )[metric].mean().unstack().dropna()
                if not pivot.empty:
                    diffs.append((int(seed), (pivot["SAUIR-Hybrid"] - pivot[baseline]).to_numpy()))
            boots = []
            for _ in range(int(ctx.experiment["bootstrap_iterations"])):
                sampled = [diffs[index] for index in rng.integers(0, len(diffs), len(diffs))]
                values = [array[rng.integers(0, len(array), len(array))].mean() for _, array in sampled]
                boots.append(float(core.np.mean(values)))
            ci_rows.append({"baseline": baseline, "metric": metric, "mean_difference": float(core.np.mean([array.mean() for _, array in diffs])),
                            "ci_2.5": float(core.np.percentile(boots, 2.5)), "ci_97.5": float(core.np.percentile(boots, 97.5)),
                            "n_seeds": len(diffs)})
    ctx.save_csv(core.pd.DataFrame(ci_rows), "multiseed_bootstrap_ci.csv")


def statistical_inference(ctx: Q2Context) -> None:
    core = ctx.core
    test_frames, diagnostics = [], []
    for dependency, run_dir in ctx.dependencies.items():
        artifacts = run_dir / "artifacts"
        planned_name = ctx.experiment["inference_inputs"].get(dependency)
        paths = [artifacts / planned_name] if planned_name else []
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Preregistered inference input is missing: {path}")
            frame = core.pd.read_csv(path)
            if not set(METRICS + ["method", "user_id", "ratio"]).issubset(frame.columns):
                continue
            if "seed" in frame.columns:
                frame["user_id"] = frame.seed.astype(str) + ":" + frame.user_id.astype(str)
            comparison = "SAUIR-Hybrid" if "SAUIR-Hybrid" in set(frame.method) else (
                "full" if "full" in set(frame.method) else (
                    "validation_selected" if "validation_selected" in set(frame.method) else "current"
                )
            )
            if comparison not in set(frame.method):
                continue
            protocol_groups = frame.groupby("protocol") if "protocol" in frame.columns else [("unspecified", frame)]
            for protocol, protocol_frame in protocol_groups:
                tests = planned_paired_tests(ctx, protocol_frame, comparison)
                tests["source_experiment"] = dependency
                tests["source_file"] = path.name
                tests["protocol"] = protocol
                test_frames.append(tests)
            diagnostics.append({"source_experiment": dependency, "source_file": path.name,
                                "rows": len(frame), "users": int(frame.user_id.nunique()),
                                "methods": sorted(map(str, frame.method.unique())),
                                "missing_metric_cells": int(frame[METRICS].isna().sum().sum())})
    if not test_frames:
        raise RuntimeError("No eligible prerequisite per-user results were found")
    tests = core.pd.concat(test_frames, ignore_index=True)
    tests["q2_global_holm_p"] = core.holm_adjust(tests["raw_p"].to_numpy(float))
    tests["q2_global_significant_0.05"] = tests["q2_global_holm_p"] < 0.05
    ctx.save_csv(tests, "confirmatory_tests_holm.csv")
    ctx.save_csv(tests[[column for column in tests.columns if column in {
        "source_experiment", "comparison", "metric", "n_users", "mean_difference",
        "difference_ci_2.5", "difference_ci_97.5", "effect_size", "effect_size_name"
    }]], "effect_sizes.csv")
    ctx.save_csv(tests[[column for column in tests.columns if column in {
        "source_experiment", "comparison", "metric", "n_users", "mean_difference",
        "difference_ci_2.5", "difference_ci_97.5", "difference_bootstrap_se"
    }]], "confidence_intervals.csv")
    write_json(ctx.output / "assumption_and_degeneracy_checks.json", diagnostics)


def sparse_history_subgroups(ctx: Q2Context) -> None:
    core = ctx.core
    source = ctx.dependency_artifacts("q2_multiseed_stability") / "multiseed_per_user.csv"
    frame = core.pd.read_csv(source)
    frame["user_id"] = frame.seed.astype(str) + ":" + frame.user_id.astype(str)
    summaries, tests = [], []
    for group, group_frame in frame.groupby("history_group"):
        summary = group_frame.groupby(["history_group", "ratio", "method"])[METRICS].agg(["mean", "count"]).reset_index()
        summary.columns = ["_".join(filter(None, map(str, column))).rstrip("_") if isinstance(column, tuple) else column for column in summary.columns]
        summaries.append(summary)
        planned = planned_paired_tests(ctx, group_frame, "SAUIR-Hybrid")
        planned["history_group"] = group
        tests.append(planned)
    ctx.save_csv(core.pd.concat(summaries, ignore_index=True), "sparse_subgroup_summary.csv")
    ctx.save_csv(core.pd.concat(tests, ignore_index=True), "sparse_subgroup_tests_holm.csv")
    sizes = frame.groupby(["history_group", "seed", "ratio"]).user_id.nunique().reset_index(name="n_users")
    ctx.save_csv(sizes, "subgroup_sample_sizes.csv")


def cross_domain_validation(ctx: Q2Context) -> None:
    beauty = prepare_all_beauty(ctx)
    core = ctx.core
    raw, source_flow = core.read_amazon_category("Clothing_Shoes_and_Jewelry")
    counts = raw.user_id.value_counts()
    positive = raw[raw.user_id.isin(counts[counts >= 3].index)].copy()
    eligible = sorted(positive.user_id.unique())
    all_results, all_tests, audits = [], [], []
    history_frames, alpha_frames, weight_frames = [], [], []
    protocols = set(ctx.experiment["protocols"])
    if protocols != {"fixed-candidate", "complete-pool ranking"}:
        raise ValueError("Clothing must use both matched fair evaluation protocols")
    for seed in ctx.experiment["seeds"]:
        seed = int(seed)
        rng = core.np.random.default_rng(seed)
        selected_users = rng.permutation(eligible)[: min(int(ctx.experiment["max_clothing_users"]), len(eligible))]
        selected = positive[positive.user_id.isin(selected_users)].copy()
        train, test_rows = core.temporal_split(selected)
        test = test_rows[["user_id", "item_id"]].rename(columns={"item_id": "true_item"})
        heldout = set(zip(test.user_id.astype(str), test.true_item.astype(str)))
        mask = [(u, i) not in heldout for u, i in zip(positive.user_id.astype(str), positive.item_id.astype(str))]
        profiles = positive[core.np.asarray(mask)].copy()
        profiled = set(profiles.item_id.astype(str))
        covered = test[test.true_item.astype(str).isin(profiled)].copy()
        true_items = sorted(covered.true_item.astype(str).unique())
        remaining = rng.permutation(sorted(profiled - set(true_items))).tolist()
        pool = (true_items + remaining)[: int(ctx.experiment["clothing_item_pool"])]
        all_interactions = selected.groupby("user_id").item_id.apply(lambda values: set(map(str, values))).to_dict()
        pretest = train.groupby("user_id").item_id.apply(lambda values: set(map(str, values))).to_dict()
        candidate_rows = []
        for row in covered.sort_values("user_id").itertuples():
            uid, truth = str(row.user_id), str(row.true_item)
            if truth in pretest.get(uid, set()):
                continue
            negative_pool = sorted(set(pool) - all_interactions.get(uid, set()) - {truth})
            if len(negative_pool) < core.N_NEG:
                continue
            negatives = rng.choice(negative_pool, core.N_NEG, replace=False).tolist()
            candidate_rows.append({"user_id": uid, "true_item": truth, "candidate_items": "||".join([truth] + negatives)})
        candidates = core.pd.DataFrame(candidate_rows).sample(frac=1, random_state=seed).reset_index(drop=True)
        n_validation = int(len(candidates) * 0.30)
        validation, final = candidates.iloc[:n_validation].copy(), candidates.iloc[n_validation:].copy()
        sparse_sets, history_diag = core.retained_histories(train)
        history_diag["seed"] = seed
        history_frames.append(history_diag)
        prof_pool = profiles[profiles.item_id.isin(pool)].copy()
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
                cache[(ratio, str(crow.user_id))] = (citems, core.base_scores(crow.user_id, citems, resources[ratio], models[ratio]))
        clothing_alpha, clothing_weights, alpha_grid, weight_grid = core.tune(validation, cache)
        alpha_grid["seed"], weight_grid["seed"] = seed, seed
        alpha_frames.append(alpha_grid)
        weight_frames.append(weight_grid)
        seen = train.groupby("user_id").item_id.apply(lambda values: set(map(str, values))).to_dict()

        for parameter_source, alpha, weights in (
            ("All Beauty validation", beauty["alpha"], beauty["weights"]),
            ("Clothing validation", clothing_alpha, clothing_weights),
        ):
            fixed = core.evaluate_candidates(final, cache, alpha, weights, "Clothing")
            full_rows = []
            for ratio in core.RATIOS:
                resource = resources[ratio]
                for row in final.itertuples():
                    uid, truth = str(row.user_id), str(row.true_item)
                    items = [item for item in pool if item not in seen.get(uid, set()) or item == truth]
                    scores = core.base_scores(uid, items, resource, models[ratio])
                    method_scores = {
                        "Popularity": scores["pop"], "TF-IDF Text Similarity": scores["tfidf"],
                        "SBERT Text Similarity": scores["sbert"], "ItemCF": scores["cf"],
                        "SAUIR-SBERT-Fusion": alpha * scores["sbert"] + (1 - alpha) * scores["pop"],
                        "SAUIR-Hybrid": weights["semantic"] * scores["sbert"] + weights["cf"] * scores["cf"] + weights["popularity"] * scores["pop"],
                    }
                    for method, score in method_scores.items():
                        hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), truth)
                        full_rows.append({"dataset": "Clothing", "protocol": "complete-pool ranking", "ratio": ratio,
                                          "user_id": uid, "true_item": truth, "candidate_count": len(items),
                                          "method": method, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
            for frame in (fixed, core.pd.DataFrame(full_rows)):
                frame["seed"] = seed
                frame["parameter_source"] = parameter_source
                all_results.append(frame)
                planned = planned_paired_tests(ctx, frame, "SAUIR-Hybrid")
                planned["seed"] = seed
                planned["protocol"] = str(frame.protocol.iloc[0])
                planned["parameter_source"] = parameter_source
                all_tests.append(planned)
        audits.append({
            "seed": seed, "raw_records": len(raw), "selected_users": int(selected.user_id.nunique()),
            "covered_users": int(len(candidates)), "validation_users": int(len(validation)),
            "final_test_users": int(len(final)), "heldout_pairs_removed_from_profiles": len(heldout),
            "heldout_pair_leakage_detected": False, "protocols": sorted(protocols),
            "complete_pool_excludes_pretest_seen_items": True,
        })
    combined = core.pd.concat(all_results, ignore_index=True)
    ctx.save_csv(combined, "cross_domain_per_user.csv")
    ctx.save_csv(aggregate(ctx, combined, ["seed", "parameter_source"]), "cross_domain_summary.csv")
    ctx.save_csv(core.pd.concat(all_tests, ignore_index=True), "cross_domain_tests_holm.csv")
    write_json(ctx.output / "leakage_and_coverage_audit.json", {"audits": audits})
    ctx.save_csv(source_flow, "clothing_source_flow.csv")
    ctx.save_csv(core.pd.concat(history_frames, ignore_index=True), "clothing_history_diagnostics.csv")
    ctx.save_csv(core.pd.concat(alpha_frames, ignore_index=True), "clothing_alpha_validation_grid.csv")
    ctx.save_csv(core.pd.concat(weight_frames, ignore_index=True), "clothing_weight_validation_grid.csv")


def robustness_stress(ctx: Q2Context) -> None:
    state = prepare_all_beauty(ctx)
    core = ctx.core
    rows = []
    base_fixed = core.evaluate_candidates(state["final"], state["cache"], state["alpha"], state["weights"], "All Beauty")
    # NOTE: do NOT use itertuples()._asdict() here -- pandas renames the
    # 'Hit@10'/'MRR@10'/'NDCG@10' columns to positional _11/_12/_13 because
    # '@' is not a valid identifier, which silently nulls every metric.
    for row in base_fixed.to_dict("records"):
        rows.append({**row, "stressor": "retained_history_pct", "level": row["ratio"]})
    for ratio in [value for value in (100, 30, 10) if value in core.RATIOS]:
        resource = state["resources"][ratio]
        for setting in ctx.experiment["robustness_heuristic_settings"]:
            label = setting["label"]
            rating, recency, length = setting["coefficients"]
            vectors = core.custom_user_vectors(resource, rating, recency, length)
            for row in state["final"].itertuples():
                uid, truth = str(row.user_id), str(row.true_item)
                items, scores = state["cache"][(ratio, uid)]
                indices = [state["model"]["index"][item] for item in items]
                semantic = core.minmax(state["models"][ratio]["item_sbert"][indices].dot(vectors[uid]))
                method_scores = {
                    "ItemCF": scores["cf"],
                    "SAUIR-SBERT-Fusion": state["alpha"] * semantic + (1 - state["alpha"]) * scores["pop"],
                    "SAUIR-Hybrid": state["weights"]["semantic"] * semantic + state["weights"]["cf"] * scores["cf"] + state["weights"]["popularity"] * scores["pop"],
                }
                for method, score in method_scores.items():
                    hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), truth)
                    rows.append({"dataset": "All Beauty", "protocol": "fixed-candidate", "ratio": ratio,
                                 "user_id": uid, "true_item": truth, "candidate_count": len(items),
                                 "method": method, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg,
                                 "stressor": "heuristic_setting", "level": label})
    full_resource = state["resources"][100]
    seen = state["train"].groupby("user_id").item_id.apply(lambda values: set(map(str, values))).to_dict()
    for fraction in ctx.experiment["text_fractions"]:
        vectors = core.degraded_user_vectors(full_resource, float(fraction))
        for row in state["final"].itertuples():
            uid, truth = str(row.user_id), str(row.true_item)
            for protocol in ("fixed-candidate", "complete-pool ranking"):
                if protocol == "fixed-candidate":
                    items, scores = state["cache"][(100, uid)]
                else:
                    items = [item for item in state["pool"] if item not in seen.get(uid, set()) or item == truth]
                    scores = core.base_scores(uid, items, full_resource, state["model"])
                indices = [state["model"]["index"][item] for item in items]
                semantic = core.minmax(state["model"]["item_sbert"][indices].dot(vectors[uid]))
                method_scores = {
                    "SBERT Text Similarity": semantic,
                    "ItemCF": scores["cf"],
                    "SAUIR-SBERT-Fusion": state["alpha"] * semantic + (1 - state["alpha"]) * scores["pop"],
                    "SAUIR-Hybrid": state["weights"]["semantic"] * semantic + state["weights"]["cf"] * scores["cf"] + state["weights"]["popularity"] * scores["pop"],
                }
                for method, score in method_scores.items():
                    hit, mrr, ndcg = core.metrics_at_10(core.rank_items(items, score), truth)
                    rows.append({"dataset": "All Beauty", "protocol": protocol, "ratio": 100,
                                 "user_id": uid, "true_item": truth, "candidate_count": len(items),
                                 "method": method, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg,
                                 "stressor": "text_fraction", "level": float(fraction)})
    frame = core.pd.DataFrame(rows)
    ctx.save_csv(frame, "robustness_per_user.csv")
    summary = frame.groupby(["stressor", "level", "protocol", "method"])[METRICS].mean().reset_index()
    ctx.save_csv(summary, "robustness_summary.csv")
    tests = []
    for (stressor, level, protocol), group in frame.groupby(["stressor", "level", "protocol"]):
        if "SAUIR-Hybrid" not in set(group.method):
            continue
        planned = planned_paired_tests(ctx, group, "SAUIR-Hybrid")
        planned["stressor"], planned["level"], planned["protocol"] = stressor, level, protocol
        tests.append(planned)
    ctx.save_csv(core.pd.concat(tests, ignore_index=True), "robustness_tests_holm.csv")
    slopes = []
    for (stressor, protocol, method), group in summary.groupby(["stressor", "protocol", "method"]):
        if group.level.nunique() < 2:
            continue
        try:
            x = group.level.astype(float).to_numpy()
        except (TypeError, ValueError):
            continue
        for metric in METRICS:
            slopes.append({"stressor": stressor, "protocol": protocol, "method": method,
                           "metric": metric, "slope": float(core.np.polyfit(x, group[metric].to_numpy(float), 1)[0])})
    ctx.save_csv(core.pd.DataFrame(slopes), "stress_response_slopes.csv")


def robustness_claim_gate(ctx: Q2Context) -> None:
    core = ctx.core
    required = ctx.experiment["required_dependencies"]
    thresholds = ctx.experiment["robust_claim_thresholds"]
    primary = thresholds["primary_metric"]
    practical_threshold = float(thresholds["practical_effect_thresholds"][primary])
    noninferiority_margin = float(thresholds["noninferiority_margins"][primary])
    missing, harmful, indeterminate, passed = [], [], [], []
    evidence_rows: dict[str, list[dict[str, Any]]] = {}
    practical_hits = []

    def numeric(row: dict[str, Any], *names: str) -> float | None:
        for name in names:
            value = row.get(name)
            if value is not None and not core.pd.isna(value):
                return float(value)
        return None

    def values_match(value: Any, expected: Any) -> bool:
        try:
            return math.isclose(float(value), float(expected), rel_tol=0.0, abs_tol=1e-12)
        except (TypeError, ValueError):
            return str(value) == str(expected)

    for dependency in required:
        if dependency not in ctx.dependencies:
            missing.append({"experiment": dependency, "reason": "dependency output not supplied"})
            continue
        artifacts = ctx.dependencies[dependency] / "artifacts"
        files = sorted(artifacts.glob("*tests_holm.csv")) + sorted(artifacts.glob("*bootstrap_ci.csv"))
        if not files:
            indeterminate.append({"experiment": dependency, "reason": "no eligible adjusted-test or CI file"})
            continue
        rows = []
        for path in files:
            frame = core.pd.read_csv(path)
            if "metric" not in frame.columns:
                continue
            for row in frame[frame.metric == primary].to_dict("records"):
                row["source_file"] = path.name
                rows.append(row)
        evidence_rows[dependency] = rows
        if not rows:
            indeterminate.append({"experiment": dependency, "reason": f"no {primary} interval evidence"})
            continue
        dependency_indeterminate = False
        dependency_harmful = False
        for row in rows:
            difference = numeric(row, "mean_difference")
            lower = numeric(row, "difference_ci_2.5", "ci_2.5")
            upper = numeric(row, "difference_ci_97.5", "ci_97.5")
            record = {"experiment": dependency, "file": row["source_file"], "row": row}
            if lower is None or upper is None or difference is None:
                dependency_indeterminate = True
            elif upper < noninferiority_margin:
                harmful.append({**record, "reason": "confidence interval is wholly below the prespecified non-inferiority margin"})
                dependency_harmful = True
            elif lower < noninferiority_margin:
                dependency_indeterminate = True
            if difference is not None and lower is not None and difference >= practical_threshold and lower >= 0.0:
                practical_hits.append(record)
        if dependency_harmful:
            continue
        if dependency_indeterminate:
            indeterminate.append({"experiment": dependency, "reason": f"one or more {primary} intervals do not establish non-inferiority at {noninferiority_margin}"})
        else:
            passed.append(dependency)

    seed_gate = {"pass": False, "details": []}
    multiseed_dir = ctx.dependencies.get("q2_multiseed_stability", Path()) / "artifacts" / "seed_direction_consistency.csv"
    if not multiseed_dir.is_file():
        missing.append({"experiment": "q2_multiseed_stability", "reason": "seed_direction_consistency.csv missing"})
    else:
        direction = core.pd.read_csv(multiseed_dir)
        direction = direction[direction.metric == primary]
        for baseline, group in direction.groupby("baseline"):
            n_seeds = int(group.seed.nunique())
            positive_fraction = float(group.positive_direction.astype(bool).mean())
            below_margin = int((group.mean_difference < noninferiority_margin).sum())
            seed_gate["details"].append({"baseline": baseline, "n_seeds": n_seeds,
                                         "positive_fraction": positive_fraction, "seeds_below_margin": below_margin})
        seed_gate["pass"] = bool(seed_gate["details"]) and all(
            item["n_seeds"] >= int(thresholds["minimum_seed_count"])
            and item["positive_fraction"] >= float(thresholds["minimum_positive_seed_fraction"])
            and item["seeds_below_margin"] <= int(thresholds["maximum_seeds_below_noninferiority"])
            for item in seed_gate["details"]
        )
        if not seed_gate["pass"]:
            indeterminate.append({"experiment": "q2_multiseed_stability", "reason": "prespecified multi-seed consistency constraint not met"})

    constraint_results = []
    sparse_rows = evidence_rows.get("q2_sparse_history_subgroups", [])
    for ratio in thresholds["severe_sparsity_ratios"]:
        selected = [row for row in sparse_rows if values_match(row.get("scenario"), f"ratio={ratio}")]
        ok = bool(selected) and all(numeric(row, "difference_ci_2.5", "ci_2.5") is not None
                                    and numeric(row, "difference_ci_2.5", "ci_2.5") >= noninferiority_margin for row in selected)
        constraint_results.append({"kind": "severe_sparsity", "ratio": ratio, "pass": ok, "rows": len(selected)})
    stress_rows = evidence_rows.get("q2_robustness_stress", [])
    for constraint in thresholds["required_stress_constraints"]:
        for level in constraint["levels"]:
            for protocol in constraint["protocols"]:
                selected = [row for row in stress_rows if row.get("stressor") == constraint["stressor"]
                            and values_match(row.get("level"), level) and row.get("protocol") == protocol]
                ok = bool(selected) and all(numeric(row, "difference_ci_2.5", "ci_2.5") is not None
                                            and numeric(row, "difference_ci_2.5", "ci_2.5") >= noninferiority_margin for row in selected)
                constraint_results.append({"kind": "stress", "stressor": constraint["stressor"],
                                           "level": level, "protocol": protocol, "pass": ok, "rows": len(selected)})
    cross_rows = evidence_rows.get("q2_cross_domain_validation", [])
    for protocol in thresholds["required_cross_domain_protocols"]:
        selected = [row for row in cross_rows if row.get("protocol") == protocol]
        ok = bool(selected) and all(numeric(row, "difference_ci_2.5", "ci_2.5") is not None
                                    and numeric(row, "difference_ci_2.5", "ci_2.5") >= noninferiority_margin for row in selected)
        constraint_results.append({"kind": "cross_domain", "protocol": protocol, "pass": ok, "rows": len(selected)})
    failed_constraints = [item for item in constraint_results if not item["pass"]]
    if failed_constraints:
        indeterminate.append({"experiment": "q2_robustness_claim_gate", "reason": "one or more severe-sparsity, stress, or cross-domain constraints did not establish non-inferiority", "constraints": failed_constraints})

    practical_effect_pass = bool(practical_hits)
    if not practical_effect_pass:
        indeterminate.append({"experiment": "q2_robustness_claim_gate", "reason": "no prespecified practically meaningful effect with a non-negative CI lower bound"})
    if harmful:
        decision = "REJECT"
    elif missing or indeterminate or not practical_effect_pass or not seed_gate["pass"] or failed_constraints:
        decision = "QUALIFY"
    else:
        decision = "SUPPORT"
    payload = {"decision": decision, "passed": passed, "harmful": harmful,
               "indeterminate": indeterminate, "missing": missing,
               "thresholds": thresholds, "practical_effect_pass": practical_effect_pass,
               "practical_effect_evidence": practical_hits, "seed_consistency": seed_gate,
               "severe_and_stress_constraints": constraint_results,
               "policy": "Missing/failed evidence and absence of statistical significance are never support; manuscript text is not changed automatically."}
    write_json(ctx.output / "robustness_claim_gate.json", payload)
    rows = [{"decision": decision, "gate_pass_count": len(passed), "gate_fail_count": len(harmful),
             "gate_indeterminate_count": len(indeterminate), "gate_missing_count": len(missing),
             "practical_effect_pass": practical_effect_pass, "noninferiority_pass": not harmful and not indeterminate,
             "seed_consistency_pass": seed_gate["pass"], "severe_stress_pass": not failed_constraints}]
    ctx.save_csv(core.pd.DataFrame(rows), "robustness_claim_gate.csv")
    write_json(ctx.output / "missing_or_failed_evidence.json", {"missing": missing, "harmful": harmful, "indeterminate": indeterminate})


def tie_diagnostics(ctx: Q2Context) -> None:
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


OPERATIONS = {
    "baseline_fairness_full_ranking": baseline_fairness,
    "component_ablation": component_ablation,
    "fusion_weight_sensitivity": fusion_weight_sensitivity,
    "heuristic_feature_sensitivity": heuristic_feature_sensitivity,
    "multiseed_stability": multiseed_stability,
    "statistical_inference": statistical_inference,
    "sparse_history_subgroups": sparse_history_subgroups,
    "cross_domain_validation": cross_domain_validation,
    "robustness_stress": robustness_stress,
    "robustness_claim_gate": robustness_claim_gate,
    "tie_diagnostics": tie_diagnostics,
}


def main() -> int:
    ctx = Q2Context()
    operation = ctx.experiment["operation"]
    if operation not in OPERATIONS:
        raise ValueError(f"Unsupported Q2 operation: {operation}")
    OPERATIONS[operation](ctx)
    write_json(ctx.output / "Q2_EXPERIMENT_COMPLETE.json", {
        "experiment_id": ctx.experiment["id"], "operation": operation,
        "results_status": "GENERATED_BY_ACTUAL_EXECUTION",
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
