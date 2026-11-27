#!/usr/bin/env python3
"""v5 data statistics for the manuscript (no SBERT, no training; ~1-2 minutes).

Re-runs exactly the frozen read -> filter -> split -> retention -> candidate steps
used by every v5 experiment and writes the tables the Data section needs to data_stats_v5/.
Usage (from 01_code):  python scripts/dump_data_stats_v5.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from q2_common import load_frozen_definitions  # noqa: E402

cfg = json.loads((ROOT / "configs" / "server_config_v5.json").read_text(encoding="utf-8"))
data_dir = (ROOT / cfg["data"]["local_dir"]).resolve()
settings = {"seed": 2026, "ratios": [100, 70, 50, 30, 10],
            "max_records_per_category": cfg["data"]["max_records_per_category"]}
core = load_frozen_definitions(settings, data_dir)
pd = core.pd

raw, source_flow = core.read_amazon_category("All_Beauty", max_records=int(cfg["data"]["max_records_all_beauty"]))
beauty, filter_flow = core.filter_all_beauty(raw)
flow = pd.concat([source_flow, filter_flow], ignore_index=True)
train, test = core.temporal_split(beauty)
sparse, hist = core.retained_histories(train)
pool = sorted(train.item_id.astype(str).unique())
cand, val, final, excl = core.build_candidates(train, test, pool)

out = ROOT / "data_stats_v5"
out.mkdir(exist_ok=True)
flow.to_csv(out / "all_beauty_filtering_flow.csv", index=False)
hist.to_csv(out / "all_beauty_history_diagnostics.csv", index=False)
excl.reason.value_counts().rename_axis("reason").reset_index(name="users").to_csv(out / "excluded_reasons.csv", index=False)

fin = set(final.user_id.astype(str))
rows = []
for ratio, df in sparse.items():
    c = df[df.user_id.astype(str).isin(fin)].groupby("user_id").size()
    rows.append({"ratio": ratio, "test_users": int(len(c)), "users_1_review": int((c == 1).sum()),
                 "median_reviews": float(c.median()), "mean_reviews": float(c.mean())})
pd.DataFrame(rows).to_csv(out / "test_cohort_history.csv", index=False)

summary = {
    "source_lines_read": int(source_flow.loc[source_flow.stage == "source_records_read", "records"].iloc[0]),
    "filtered_records": int(len(beauty)), "users": int(beauty.user_id.nunique()), "items": int(beauty.item_id.nunique()),
    "train_records": int(len(train)), "train_pool_items": int(len(pool)), "test_users": int(len(test)),
    "validation_users": int(len(val)), "final_test_users": int(len(final)), "excluded_users": int(len(excl)),
    "train_density": float(len(train) / (train.user_id.nunique() * len(pool))),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(excl.reason.value_counts().to_string())
