import glob, numpy as np, pandas as pd
def load(run, root):
    f = glob.glob(f"{root}/output/{run}/*/artifacts/baseline_fairness_per_user.csv")
    assert len(f) == 1, (run, f)
    return pd.read_csv(f[0], low_memory=False)
def wide(d, ratio, proto, col='NDCG@10'):
    p = 'fixed-candidate' if proto == 'FC' else 'complete-pool ranking'
    x = d[(d.ratio == ratio) & (d.protocol == p)]
    return x.pivot_table(index='user_id', columns='method', values=col)
def boot(v, B=2000, seed=2026):
    v = np.asarray(v, float); n = len(v)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, n, (B, n))].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def fmt(t):
    m, lo, hi = t; s = '†' if (lo > 0 or hi < 0) else ' '
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]{s}"
