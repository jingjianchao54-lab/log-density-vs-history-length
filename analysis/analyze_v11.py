"""Analysis of the v11 runs (RQ3 follow-up), following analysis_plan_v11.md.
Usage: python analyze_v11.py <results root containing output/v11_*> . Writes v11_numbers.json next to this script.
Outcome d = SBERT-Text-Tower minus LightGCN, NDCG@10, ratio 10 (also GF-CF, complete-pool). Bootstrap: 2,000
resamples over users, generator seeded 2026; seed-pooled intervals resample users within seeds (seed = stratum)."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
TAG = {"All Beauty": "ab", "Handmade Products": "hm"}
PROTOS = ["fixed-candidate", "complete-pool ranking"]
CMP = ["LightGCN", "GF-CF"]
MAIN_G = {"All Beauty": "/mnt/user-data/uploads/SAUIR_Project_Package/02_experiments/q2_baseline_fairness_full_ranking/43d635c08701bc99/artifacts/baseline_fairness_per_user.csv",
          "Handmade Products": "/home/claude/v7res/output/q2_baseline_fairness_full_ranking/87d24e4361a3c177/artifacts/baseline_fairness_per_user.csv"}
V10 = Path("/home/claude/v10res")


def boot(x, strata=None):
    x = np.asarray(x, float); rng = np.random.default_rng(2026)
    if strata is None:
        bs = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    else:
        strata = np.asarray(strata); groups = [np.where(strata == s)[0] for s in np.unique(strata)]
        bs = np.zeros(2000)
        for g in groups:
            bs += x[g][rng.integers(0, len(g), (2000, len(g)))].sum(1)
        bs /= len(x)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x))]


def run_dir(root, eid):
    h = glob.glob(str(root / "output" / eid / "*" / "artifacts"))
    if len(h) != 1:
        return None
    return Path(h[0])


def per_user(path):
    t = pd.read_csv(path / "baseline_fairness_per_user.csv")
    return t.pivot_table(index=["protocol", "ratio", "user_id"], columns="method", values="NDCG@10")


def diag(path):
    p = path / "v11_world_diagnostics.json"
    return json.load(open(p)) if p.exists() else None


def pooled(root, ids):
    paths = [run_dir(root, e) for e in ids]
    if any(p is None for p in paths):
        return None, None
    frames = [per_user(p) for p in paths]
    users = [set(f.loc[("fixed-candidate", 10)].index) for f in frames]
    assert all(not (users[i] & users[j]) for i in range(len(users)) for j in range(i + 1, len(users))), "folds overlap"
    return pd.concat(frames), [diag(p) for p in paths]


def d(w, proto, ratio, cf):
    x = w.loc[(proto, ratio)]
    return x["SBERT-Text-Tower"] - x[cf]


out = {"density": {}, "timecut": {}, "seeds": {}, "status": {}}
for cat, tag in TAG.items():
    # ---------------- D2: random density series + global (main seed, ratios 100/10)
    g10 = run_dir(ROOT, f"v11_{tag}_g10")
    if g10 is not None:
        wg = per_user(g10); out["status"][f"{cat}|g10"] = True
        series = {}
        for q in (10, 30, 50, 70, 100):
            w, dg = pooled(ROOT, [f"v11_{tag}_sub{q}_f{k}" for k in range(4)])
            if w is None:
                continue
            series[q] = w
            shares = [x["kept_share"]["10"] for x in dg]; per_item = [x["kept_rows"]["10"] / x["pool_items"] for x in dg]
            out["density"][f"{cat}|sub{q}|kept_share"] = [float(np.mean(shares)), float(min(shares)), float(max(shares))]
            out["density"][f"{cat}|sub{q}|per_item"] = [float(np.mean(per_item)), float(min(per_item)), float(max(per_item))]
            for p in PROTOS:
                for cf in CMP:
                    out["density"][f"{cat}|sub{q}|{p}|{cf}"] = boot(d(w, p, 10, cf).values)
                for m in ("SBERT-Text-Tower", "LightGCN", "GF-CF"):
                    out["density"][f"{cat}|sub{q}|{p}|{m}|mean"] = float(w.loc[(p, 10)][m].mean())
        for p in PROTOS:
            for cf in CMP:
                out["density"][f"{cat}|global|{p}|{cf}"] = boot(d(wg, p, 10, cf).values)
            for m in ("SBERT-Text-Tower", "LightGCN", "GF-CF"):
                out["density"][f"{cat}|global|{p}|{m}|mean"] = float(wg.loc[(p, 10)][m].mean())
        dg0 = diag(g10)
        if dg0:
            out["density"][f"{cat}|global|kept_share"] = dg0["kept_share"]["10"]
            out["density"][f"{cat}|global|per_item"] = dg0["kept_rows"]["10"] / dg0["pool_items"]
        # H2: q=100 vs q=10 paired; Spearman over q; H3: q=10 vs global paired
        if 10 in series and 100 in series:
            for p in PROTOS:
                for cf in CMP:
                    a = d(series[100], p, 10, cf); b = d(series[10], p, 10, cf).reindex(a.index)
                    out["density"][f"{cat}|H2|{p}|{cf}"] = boot((a - b).values)
                    qs = sorted(series)
                    xs = [out["density"][f"{cat}|sub{q}|kept_share"][0] for q in qs]
                    ys = [out["density"][f"{cat}|sub{q}|{p}|{cf}"][0] for q in qs]
                    out["density"][f"{cat}|H2spearman|{p}|{cf}"] = float(spearmanr(xs, ys).correlation)
                    c = d(wg, p, 10, cf); s10 = d(series[10], p, 10, cf).reindex(c.index)
                    out["density"][f"{cat}|H3|{p}|{cf}"] = boot((s10 - c).values)
        # ---------------- D3: time cut
        tc_ids = [f"v11_{tag}_tc_f{k}" for k in range(4)]
        w, dgs = pooled(ROOT, tc_ids)
        if w is not None:
            for k, (eid, dk) in enumerate(zip(tc_ids, dgs)):
                wk = per_user(run_dir(ROOT, eid))
                out["timecut"][f"{cat}|f{k}|diag"] = {"cut": dk["cut_date"], "last": dk["fold_heldout_last"],
                                                      "kept_share": dk["kept_share"]["10"], "per_item": dk["kept_rows"]["10"] / dk["pool_items"],
                                                      "fold_rows_after_cut": dk["fold_rows_on_or_after_cut"]["10"],
                                                      "users": dk["evaluated_users"]}
                for p in PROTOS:
                    for cf in CMP:
                        out["timecut"][f"{cat}|f{k}|{p}|{cf}"] = boot(d(wk, p, 10, cf).values)
                        c = d(wg, p, 10, cf); e = d(wk, p, 10, cf); c = c.reindex(e.index)
                        out["timecut"][f"{cat}|f{k}|{p}|{cf}|minus_global"] = boot((e - c).values)
            for p in PROTOS:
                for cf in CMP:
                    out["timecut"][f"{cat}|pooled|{p}|{cf}"] = boot(d(w, p, 10, cf).values)
                    c = d(wg, p, 10, cf); e = d(w, p, 10, cf).reindex(c.index)
                    out["timecut"][f"{cat}|H4|{p}|{cf}"] = boot((e - c).values)
    # ---------------- D1: seeds (ratios 100/30/10); seed 2026 from the main study and v10
    changes, strata = {}, {}
    for s in (2026, 2027, 2028, 2029, 2030):
        if s == 2026:
            G = pd.read_csv(MAIN_G[cat]).pivot_table(index=["protocol", "ratio", "user_id"], columns="method", values="NDCG@10")
            T, _ = pooled(V10, [f"v10_{tag}_fold{k}" for k in range(4)])
        else:
            gp = run_dir(ROOT, f"v11_{tag}_s{s}_g")
            if gp is None:
                continue
            G = per_user(gp)
            T, _ = pooled(ROOT, [f"v11_{tag}_s{s}_f{k}" for k in range(4)])
            if T is None:
                continue
        for p in PROTOS:
            for r in (10, 30, 100):
                for cf in CMP:
                    gd = d(G, p, r, cf); td = d(T, p, r, cf).reindex(gd.index)
                    out["seeds"][f"{cat}|{s}|{p}|{r}|{cf}|G"] = boot(gd.values)
                    out["seeds"][f"{cat}|{s}|{p}|{r}|{cf}|T"] = boot(td.values)
                    out["seeds"][f"{cat}|{s}|{p}|{r}|{cf}|T-G"] = boot((td - gd).values)
                    changes.setdefault((p, r, cf), []).append((td - gd).values)
                    strata.setdefault((p, r, cf), []).append(np.full(len(gd), s))
                    out["seeds"].setdefault(f"{cat}|pooledT|{p}|{r}|{cf}|parts", []).append(td.values.tolist())
    for key, parts in changes.items():
        p, r, cf = key
        out["seeds"][f"{cat}|pooled|{p}|{r}|{cf}|T-G"] = boot(np.concatenate(parts), np.concatenate(strata[key]))
        out["seeds"][f"{cat}|pooled|{p}|{r}|{cf}|nseeds"] = len(parts)
        tparts = out["seeds"].pop(f"{cat}|pooledT|{p}|{r}|{cf}|parts")
        out["seeds"][f"{cat}|pooled|{p}|{r}|{cf}|T"] = boot(np.concatenate(tparts), np.concatenate(strata[key]))
json.dump(out, open(HERE / "v11_numbers.json", "w"), indent=1)
print({k: len(v) for k, v in out.items()})
