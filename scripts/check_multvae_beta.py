#!/usr/bin/env python3
"""One more edge step for MultVAE beta (beta=2.0 is still on the edge: 1.6 -> 2.0 gained +0.0035).
Same objective as v6 selection: validation NDCG@10 averaged over the five ratios, seed 2026.
Usage (project root):  python scripts/check_multvae_beta.py 2>&1 | tee logs/select_v6_multvae_beta.log"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_v6_edge_extension as ext

ext.setup()
from q2_common import Q2Context, evaluate_embedding_model_with_state, prepare_all_beauty
from q2_suite import train_any
ctx = Q2Context(); state = prepare_all_beauty(ctx); core = ctx.core
users = sorted(state["train"].user_id.astype(str).unique())
ui = {v: i for i, v in enumerate(users)}; ii = {v: i for i, v in enumerate(state["pool"])}
best, best_beta = 0.15956254231771058, 2.0
for beta in (2.4, 2.8, 3.2):
    cfg = {"latent_dim": 128, "beta": beta, "lr": 0.001, "epochs": 80, "hidden_dim": 600}
    per = {}
    for r in core.RATIOS:
        ue, ie = train_any(core, "MultVAE", state["sparse"][r], ui, ii, cfg, 2026)
        per[r] = float(core.pd.DataFrame(evaluate_embedding_model_with_state(core, state, state["validation"], ue, ie, ui, ii, r, "MultVAE", "fixed-candidate"))["NDCG@10"].mean())
    avg = sum(per.values()) / len(per)
    print(f"MultVAE beta={beta} -> avg={avg:.4f} " + " ".join(f"r{r}={v:.4f}" for r, v in per.items()), flush=True)
    if avg - best >= 0.002:
        best, best_beta = avg, beta
    else:
        print(f"stop: gain {avg - best:+.4f} < 0.002", flush=True); break
print(f"==> MultVAE FINAL beta={best_beta} avg={best:.4f}")
