#!/usr/bin/env python3
"""Probe candidate Amazon Reviews 2023 categories and apply the pre-registered selection rule
(analysis_plan_v7.md, section 1). Uses ONLY training-side information and counts; no model is
trained and no test outcome is looked at.

The reading, filtering, temporal split and candidate-eligibility logic replicate
src/canonical_v2_pipeline.py exactly (read_amazon_category, filter_all_beauty, temporal_split,
build_candidates). Run it on All_Beauty too: it must reproduce 2,328 training users, 3,275 pool
items, 426 validation and 995 test users, otherwise the probe is not faithful and must not be used.

Usage (project root):
    python scripts/probe_v7_categories.py data/raw/review_categories All_Beauty Handmade_Products Appliances Musical_Instruments
Accepts <Category>.jsonl or <Category>.jsonl.gz. Writes logs/probe_v7.csv and logs/probe_v7_decision.json.
"""
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RATIOS = [100, 70, 50, 30, 10]
N_NEG = 99
# Pre-registered rule (analysis_plan_v7.md): eligible if >= MIN_ELIGIBLE evaluation users and
# training pool <= MAX_POOL items and <= MAX_TRAIN_USERS training users; among eligible candidates (All_Beauty excluded), pick the one
# whose number of training users is closest to All Beauty's 2,328.
MIN_ELIGIBLE = 1400
MAX_POOL = 12000
MAX_TRAIN_USERS = 15000
TARGET_USERS = 2328


def open_any(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8")


def read_category(path: Path) -> pd.DataFrame:
    rows = []
    with open_any(path) as fh:
        for i, line in enumerate(fh):
            try:
                x = json.loads(line)
                uid, iid, rating = x.get("user_id"), x.get("parent_asin"), x.get("rating")
                text = (str(x.get("title", "")) + " " + str(x.get("text", ""))).strip()
                if uid is None or iid is None or rating is None:
                    continue
                if len(text.split()) < 5:
                    continue
                if float(rating) < 4:
                    continue
                rows.append((str(uid), str(iid), float(rating), len(text.split()), x.get("timestamp"), i))
            except Exception:
                continue
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "n_words", "timestamp", "source_row"])
    df["date"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms", errors="coerce")
    return df.dropna(subset=["date"]).drop(columns="timestamp")


def core_filter(df: pd.DataFrame) -> pd.DataFrame:
    c = df.user_id.value_counts(); df = df[df.user_id.isin(c[c >= 3].index)]
    c = df.item_id.value_counts(); df = df[df.item_id.isin(c[c >= 2].index)]
    c = df.user_id.value_counts(); df = df[df.user_id.isin(c[c >= 3].index)]
    return df.copy()


def gini(counts: np.ndarray) -> float:
    x = np.sort(counts.astype(float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if n else float("nan")


def probe(name: str, path: Path) -> dict:
    raw = read_category(path)
    df = core_filter(raw)
    df = df.sort_values(["user_id", "date", "source_row"], kind="mergesort")
    train = df.groupby("user_id", group_keys=False).head(-1)
    test = df.groupby("user_id", group_keys=False).tail(1)
    pool = set(train.item_id.astype(str))
    seen = train.groupby("user_id").item_id.apply(lambda s: set(map(str, s))).to_dict()
    reasons = {"true_item_not_in_training_pool": 0, "true_item_already_seen": 0, "fewer_than_99_negatives": 0}
    eligible = 0
    for row in test.itertuples():
        uid, truth = str(row.user_id), str(row.item_id)
        if truth not in pool: reasons["true_item_not_in_training_pool"] += 1
        elif truth in seen.get(uid, set()): reasons["true_item_already_seen"] += 1
        elif len(pool) - len(seen.get(uid, set()) & pool) - 1 < N_NEG: reasons["fewer_than_99_negatives"] += 1
        else: eligible += 1
    n_val = max(80, int(eligible * 0.30))
    hist = train.groupby("user_id").size()
    single_at_10 = int(sum(1 for n in hist if max(1, math.ceil(n * 10 / 100)) == 1))
    pop = train.item_id.value_counts().to_numpy()
    top1 = max(1, int(round(len(pop) * 0.01)))
    return {
        "category": name, "positive_records": len(raw),
        "filtered_records": len(df), "train_users": int(train.user_id.nunique()),
        "pool_items": len(pool), "train_interactions": len(train),
        "density_pct": 100 * len(train) / (train.user_id.nunique() * len(pool)),
        "median_train_history": float(hist.median()),
        "users_single_review_at_10pct": single_at_10,
        "eligible_eval_users": eligible, "validation_users": n_val, "test_users": eligible - n_val,
        **{f"excluded_{k}": v for k, v in reasons.items()},
        "train_popularity_gini": gini(pop), "top1pct_items_share_of_train": float(pop[:top1].sum() / pop.sum()),
        "median_review_words": float(df.n_words.median()),
    }


def main() -> None:
    data_dir = Path(sys.argv[1]); names = sys.argv[2:]
    rows = []
    for name in names:
        path = next((p for p in (data_dir / f"{name}.jsonl", data_dir / f"{name}.jsonl.gz") if p.is_file()), None)
        if path is None:
            print(f"MISSING: {name}.jsonl(.gz) in {data_dir}", flush=True); continue
        print(f"probing {path} ...", flush=True)
        r = probe(name, path); rows.append(r)
        print(json.dumps(r, indent=1), flush=True)
    out = pd.DataFrame(rows)
    Path("logs").mkdir(exist_ok=True)
    out.to_csv("logs/probe_v7.csv", index=False)
    decision = {"rule": f"eligible_eval_users >= {MIN_ELIGIBLE}, pool_items <= {MAX_POOL}, train_users <= {MAX_TRAIN_USERS}; "
                        f"closest train_users to {TARGET_USERS}; All_Beauty excluded"}
    beauty = out[out.category == "All_Beauty"]
    if len(beauty):
        b = beauty.iloc[0]
        ok = (b.train_users == 2328 and b.pool_items == 3275 and b.validation_users == 426 and b.test_users == 995)
        decision["all_beauty_reproduced"] = bool(ok)
        if not ok:
            decision["selected"] = None
            decision["note"] = "STOP: probe does not reproduce All Beauty; report to Claude"
    cand = out[(out.category != "All_Beauty") & (out.eligible_eval_users >= MIN_ELIGIBLE) & (out.pool_items <= MAX_POOL) & (out.train_users <= MAX_TRAIN_USERS)]
    if "selected" not in decision:
        if len(cand):
            pick = cand.iloc[(cand.train_users - TARGET_USERS).abs().argsort()].iloc[0]
            decision["selected"] = str(pick.category)
        else:
            decision["selected"] = None
            decision["note"] = "STOP: no candidate meets the rule; report to Claude"
    Path("logs/probe_v7_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print("DECISION:", json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
