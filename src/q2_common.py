"""Shared, non-executing bridge to the frozen Canonical V2 implementation."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PIPELINE = PACKAGE_ROOT / "src" / "canonical_v2_pipeline.py"
FROZEN_PREPARED_STATE_GLOBALS = frozenset({"beauty_train", "beauty_model"})


class FrozenRuntimeNamespace:
    """Attribute facade over the exact globals mapping used by frozen functions."""

    def __init__(self, namespace: dict[str, Any]) -> None:
        object.__setattr__(self, "_namespace", namespace)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._namespace[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self._namespace[name] = value

    def has_runtime_global(self, name: str) -> bool:
        return name in self._namespace


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _definition_bootstrap(settings: dict[str, Any]) -> dict[str, Any]:
    """Globals needed while the frozen function/class definitions are created."""
    seed = int(settings["seed"])
    return {
        "__name__": "sauir_frozen_definitions",
        "RUN_SEED": seed,
        "RATIOS": [int(value) for value in settings.get("ratios", [100, 70, 50, 30, 10])],
        "TEXT_FRACTIONS": [float(value) for value in settings.get("text_fractions", [1.0, 0.5, 0.25, 0.1])],
        "K": int(settings.get("top_k", 10)),
        "N_NEG": int(settings.get("negative_candidates", 99)),
        "BOOTSTRAP_ITERATIONS": int(settings.get("bootstrap_iterations", 1000)),
        "MAX_RECORDS": int(settings.get("max_records_per_category", 200000)),
    }


def _load_definition_namespace(source: str, source_path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Bootstrap constants, then execute frozen imports and definitions in two stages."""
    tree = ast.parse(source, filename=str(source_path))
    namespace = _definition_bootstrap(settings)
    stages = (
        [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))],
        [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))],
    )
    for body in stages:
        module = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module, str(source_path), "exec"), namespace)
    return namespace


def load_frozen_definitions(settings: dict[str, Any], data_dir: Path) -> FrozenRuntimeNamespace:
    """Load imports/definitions only; no frozen top-level experiment is executed."""
    source = FROZEN_PIPELINE.read_text(encoding="utf-8")
    namespace = _load_definition_namespace(source, FROZEN_PIPELINE, settings)
    seed = namespace["RUN_SEED"]
    namespace.update(
        {
            "SOURCE_SNAPSHOTS": [],
            "RUNTIME_LOG": [],
            "METHODS": [
                "Popularity",
                "TF-IDF Text Similarity",
                "SAUIR-Fusion",
                "SAUIR-SBERT-Fusion",
                "ItemCF",
                "SAUIR-Hybrid",
            ],
            "display": lambda *args, **kwargs: None,
        }
    )
    namespace["DEVICE"] = namespace["torch"].device(
        "cuda" if namespace["torch"].cuda.is_available() else "cpu"
    )

    def local_dataset_file(*args: Any, **kwargs: Any) -> str:
        filename = kwargs.get("filename")
        if filename is None and len(args) >= 2:
            filename = args[1]
        candidate = data_dir / Path(str(filename)).name
        if not candidate.is_file():
            raise FileNotFoundError(f"Required Q2 raw dataset is missing: {candidate}")
        return str(candidate)

    namespace["hf_hub_download"] = local_dataset_file
    random.seed(seed)
    namespace["np"].random.seed(seed)
    namespace["torch"].manual_seed(seed)
    if namespace["torch"].cuda.is_available():
        namespace["torch"].cuda.manual_seed_all(seed)
        namespace["torch"].backends.cudnn.deterministic = True
        namespace["torch"].backends.cudnn.benchmark = False
    return FrozenRuntimeNamespace(namespace)


def bind_prepared_runtime_state(core: FrozenRuntimeNamespace, state: dict[str, Any]) -> None:
    """Bind the prepared All Beauty state required by legacy modern-baseline evaluation."""
    missing = sorted({"train", "model"} - set(state))
    if missing:
        raise KeyError(f"Prepared Q2 state is missing required fields: {missing}")
    core.beauty_train = state["train"]
    core.beauty_model = state["model"]
    unresolved = sorted(name for name in FROZEN_PREPARED_STATE_GLOBALS if not core.has_runtime_global(name))
    if unresolved:
        raise RuntimeError(f"Frozen runtime globals were not bound: {unresolved}")


def evaluate_embedding_model_with_state(
    core: FrozenRuntimeNamespace,
    state: dict[str, Any],
    test_df: Any,
    user_emb: Any,
    item_emb: Any,
    user_index: dict[str, int],
    item_index: dict[str, int],
    ratio: int,
    method: str,
    protocol: str,
) -> Any:
    """Invoke the unchanged frozen evaluator after explicit prepared-state binding."""
    bind_prepared_runtime_state(core, state)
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
    return rows


class Q2Context:
    def __init__(self) -> None:
        config_path = Path(os.environ["SAUIR_CONFIG_PATH"]).resolve()
        self.resolved = json.loads(config_path.read_text(encoding="utf-8"))
        self.experiment = self.resolved["experiment"]
        self.output = Path(os.environ["SAUIR_OUTPUT_DIR"]).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(os.environ["SAUIR_DATA_DIR"]).resolve()
        self.model_path = Path(os.environ["SAUIR_SBERT_NAME"]).resolve()
        settings = {
            **self.experiment,
            "max_records_per_category": self.resolved["data"]["max_records_per_category"],
        }
        self.core = load_frozen_definitions(settings, self.data_dir)
        self.core.OUT = self.output
        model_free_operations = {
            "statistical_inference",
            "sparse_history_subgroups",
            "robustness_claim_gate",
        }
        self.sbert_model = None
        if self.experiment["operation"] not in model_free_operations:
            self.sbert_model = self.core.SentenceTransformer(
                str(self.model_path), device=str(self.core.DEVICE)
            )
            self.core.sbert_model = self.sbert_model
        dependency_json = os.environ.get("SAUIR_DEPENDENCY_OUTPUTS_JSON", "{}")
        self.dependencies = {
            key: Path(value).resolve() for key, value in json.loads(dependency_json).items()
        }
        write_json(
            self.output / "q2_provenance.json",
            {
                "experiment_id": self.experiment["id"],
                "operation": self.experiment["operation"],
                "seed": self.experiment["seed"],
                "frozen_pipeline": str(FROZEN_PIPELINE.relative_to(PACKAGE_ROOT)),
                "frozen_pipeline_sha256": sha256(FROZEN_PIPELINE),
                "raw_inputs": {
                    path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                    for path in sorted(self.data_dir.glob("*.jsonl"))
                },
                "offline_model_path": str(self.model_path),
                "offline_model_required_files": {
                    name: (self.model_path / name).is_file()
                    for name in ("modules.json", "config.json", "tokenizer.json")
                },
                "dependencies": {key: str(value) for key, value in self.dependencies.items()},
                "evidence_status": "NEW_Q2_EXPERIMENT_NOT_CANONICAL_V2",
            },
        )

    def save_csv(self, frame: Any, name: str) -> Path:
        path = self.output / name
        frame.to_csv(path, index=False)
        return path

    def set_seed(self, seed: int) -> None:
        self.core.RUN_SEED = int(seed)
        random.seed(seed)
        self.core.np.random.seed(seed)
        self.core.torch.manual_seed(seed)
        if self.core.torch.cuda.is_available():
            self.core.torch.cuda.manual_seed_all(seed)

    def dependency_artifacts(self, experiment_id: str) -> Path:
        if experiment_id not in self.dependencies:
            raise FileNotFoundError(f"Dependency output not supplied: {experiment_id}")
        path = self.dependencies[experiment_id] / "artifacts"
        if not path.is_dir():
            raise FileNotFoundError(f"Dependency artifacts missing: {path}")
        return path


def prepare_all_beauty(ctx: Q2Context, seed: int | None = None) -> dict[str, Any]:
    core = ctx.core
    if ctx.sbert_model is None:
        raise RuntimeError("This operation requires the configured offline SBERT model")
    if seed is not None:
        ctx.set_seed(seed)
    data_cfg = ctx.resolved["data"]
    category = str(data_cfg.get("main_category", "All_Beauty"))
    cap = int(data_cfg.get("max_records_main",
                           data_cfg.get("max_records_all_beauty", data_cfg["max_records_per_category"])))
    raw, source_flow = core.read_amazon_category(category, max_records=cap)
    beauty, filter_flow = core.filter_all_beauty(raw)
    flow = core.pd.concat([source_flow, filter_flow], ignore_index=True)
    train, test = core.temporal_split(beauty)
    sparse_sets, history_diag = core.retained_histories(train)
    pool = sorted(train.item_id.astype(str).unique())
    candidates, validation, final, excluded = core.build_candidates(train, test, pool)
    # World mode controls which interactions build the item side
    # (item review profiles, ItemCF co-occurrence, popularity).
    #   "user_only"     (legacy): item side always built from the full pre-test
    #                    data; only the scored user's profile is truncated.
    #   "global_sparse": item side at ratio r is built from the retained sets of
    #                    every user, i.e. the same interactions the trained
    #                    baselines (BPR-MF, LightGCN, EASE^R, GF-CF, MultVAE)
    #                    are retrained on at ratio r. All methods then see the
    #                    same data at every ratio.
    world_mode = str(ctx.experiment.get("world_mode", "user_only"))
    if world_mode not in {"user_only", "global_sparse", "target_only", "target_fold", "target_fold_sub", "target_timecut"}:
        raise ValueError(f"Unknown world_mode: {world_mode}")
    v11_diag = {"world_mode": world_mode, "train_rows": int(len(train))}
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
        # v10: only the test users of one fold are truncated and evaluated; all other users keep full histories.
        n_folds = int(ctx.experiment["target_folds"]); fold = int(ctx.experiment["target_fold"])
        ordered_ids = sorted(final.user_id.astype(str))
        fold_users = {u for position, u in enumerate(ordered_ids) if position % n_folds == fold}
        final = final[final.user_id.astype(str).isin(fold_users)].copy()
    if world_mode in {"target_only", "target_fold", "target_fold_sub", "target_timecut"}:
        # v8: only the evaluated test users are truncated; every other user keeps the full history.
        targets = set(final.user_id.astype(str))
        is_target = train.user_id.astype(str).isin(targets)
        keys = ["user_id", "date", "source_row"]
        others = train[~is_target]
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
    full_model = core.build_global_models(train, pool, ctx.sbert_model)
    if world_mode in {"target_fold_sub", "target_timecut"}:
        # v11: the kept log differs from the training log at every ratio, 100% included.
        models = {ratio: core.build_global_models(sparse_sets[ratio], pool, ctx.sbert_model) for ratio in core.RATIOS}
    elif world_mode in {"global_sparse", "target_only", "target_fold"}:
        models = {
            ratio: (full_model if ratio == 100 else core.build_global_models(sparse_sets[ratio], pool, ctx.sbert_model))
            for ratio in core.RATIOS
        }
    else:
        models = {ratio: full_model for ratio in core.RATIOS}
    v11_diag.update({"evaluated_users": int(len(final)),
                     "kept_rows": {int(r): int(len(f)) for r, f in sparse_sets.items()},
                     "kept_share": {int(r): float(len(f) / len(train)) for r, f in sparse_sets.items()},
                     "items_with_interaction": {int(r): int(f.item_id.nunique()) for r, f in sparse_sets.items()},
                     "pool_items": int(len(pool))})
    write_json(ctx.output / "v11_world_diagnostics.json", v11_diag)
    model = models[100] if 100 in models else full_model
    resources = {
        ratio: core.build_ratio_resource(sparse_sets[ratio], models[ratio], ctx.sbert_model)
        for ratio in core.RATIOS
    }
    cache = {}
    for ratio in core.RATIOS:
        for row in candidates.itertuples():
            items = row.candidate_items.split("||")
            cache[(ratio, str(row.user_id))] = (
                items, core.base_scores(row.user_id, items, resources[ratio], models[ratio])
            )
    alpha, weights, alpha_grid, weight_grid = core.tune(validation, cache)
    state = {
        "category": category,
        "raw": raw,
        "flow": flow,
        "filtered": beauty,
        "train": train,
        "test": test,
        "sparse": sparse_sets,
        "history_diagnostics": history_diag,
        "pool": pool,
        "candidates": candidates,
        "validation": validation,
        "final": final,
        "excluded": excluded,
        "model": model,
        "models": models,
        "world_mode": world_mode,
        "random_tie_metrics": bool(ctx.experiment.get("random_tie_metrics", False)),
        "resources": resources,
        "cache": cache,
        "alpha": alpha,
        "weights": weights,
        "alpha_grid": alpha_grid,
        "weight_grid": weight_grid,
    }
    bind_prepared_runtime_state(core, state)
    return state


def complete_pool_results(ctx: Q2Context, state: dict[str, Any], methods: Iterable[str] | None = None) -> Any:
    core = ctx.core
    methods = list(methods or core.METHODS)
    seen = state["train"].groupby("user_id").item_id.apply(lambda values: set(map(str, values))).to_dict()
    rows = []
    for ratio in core.RATIOS:
        for row in state["final"].itertuples():
            uid, truth = str(row.user_id), str(row.true_item)
            items = [item for item in state["pool"] if item not in seen.get(uid, set()) or item == truth]
            scores = core.base_scores(uid, items, state["resources"][ratio], state["models"][ratio])
            for method in methods:
                ranked = core.rank_items(items, core.score_method(method, scores, state["alpha"], state["weights"]))
                hit, mrr, ndcg = core.metrics_at_10(ranked, truth)
                rows.append({"dataset": "All Beauty", "protocol": "complete-pool ranking", "ratio": ratio,
                             "user_id": uid, "true_item": truth, "candidate_count": len(items),
                             "method": method, "Hit@10": hit, "MRR@10": mrr, "NDCG@10": ndcg})
    return core.pd.DataFrame(rows)


def attach_history_counts(ctx: Q2Context, per_user: Any, state: dict[str, Any]) -> Any:
    counts = []
    for ratio, frame in state["sparse"].items():
        series = frame.groupby("user_id").size()
        counts.extend({"ratio": ratio, "user_id": str(uid), "history_count": int(value)} for uid, value in series.items())
    count_frame = ctx.core.pd.DataFrame(counts)
    out = per_user.merge(count_frame, on=["ratio", "user_id"], how="left")
    out["history_group"] = ctx.core.pd.cut(
        out["history_count"], bins=[0, 1, 2, 5, float("inf")], labels=["1", "2", "3-5", "6+"]
    ).astype(str)
    return out


def aggregate(ctx: Q2Context, frame: Any, extra: list[str] | None = None) -> Any:
    keys = list(extra or []) + ["dataset", "protocol", "ratio", "method"]
    return frame.groupby(keys, dropna=False)[["Hit@10", "MRR@10", "NDCG@10"]].mean().reset_index()


def strongest_baseline(frame: Any, comparison: str = "SAUIR-Hybrid") -> str:
    means = frame[frame.method != comparison].groupby("method")["NDCG@10"].mean().sort_values(ascending=False)
    if means.empty:
        raise ValueError("No eligible baseline found")
    return str(means.index[0])


def planned_paired_tests(ctx: Q2Context, frame: Any, comparison: str, baselines: Iterable[str] | None = None) -> Any:
    core = ctx.core
    baselines = list(baselines or sorted(set(frame.method) - {comparison}))
    pieces = []
    for baseline in baselines:
        subset = frame[frame.method.isin([comparison, baseline])].copy()
        if subset.empty:
            continue
        tests = core.paired_test_table(subset, comparison_method=comparison, condition_col="ratio")
        tests["planned_baseline"] = baseline
        pieces.append(tests[tests.baseline == baseline])
    return core.pd.concat(pieces, ignore_index=True) if pieces else core.pd.DataFrame()
