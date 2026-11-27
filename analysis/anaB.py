"""Part B of the fourth plan (analysis_plan_v14.md): H8 (density series over five seeds) and H9 (time cut over seeds).
Seed 2026 = second-plan runs (v11_*), seeds 2027-2030 = v14_* runs. Usage: python anaB.py [root_v14]"""
import sys, glob, json, pickle
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, '/home/claude/v13/ana')
from lib import load, wide, boot, fmt

R11 = '/home/claude/v13/src_v11'
R14 = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/v14/resB'
S, Q = 'SBERT-Text-Tower', (10, 30, 50, 70, 100)
SEEDS = (2026, 2027, 2028, 2029, 2030)


def name(t, seed, suf):
    return (R11, f'v11_{t}_{suf}') if seed == 2026 else (R14, f'v14_{t}_s{seed}_{suf}')


def diag(t, seed, suf):
    root, run = name(t, seed, suf)
    f = glob.glob(f'{root}/output/{run}/*/artifacts/v11_world_diagnostics.json'); assert len(f) == 1, (run, f)
    return json.load(open(f[0]))


def world(t, seed, suf, proto, m):
    """per-user d (SBERT - m) at 10%; folds pooled for fold designs"""
    if suf == 'g10':
        root, run = name(t, seed, 'g10'); w = wide(load(run, root), 10, proto)
        return (w[S] - w[m])
    parts = []
    for k in range(4):
        root, run = name(t, seed, f'{suf}_f{k}'); w = wide(load(run, root), 10, proto); parts.append(w[S] - w[m])
    d = pd.concat(parts); assert d.index.is_unique, (t, seed, suf)
    return d


def strat(vs, B=2000, seed=2026):
    """pooled mean with users resampled within seeds"""
    rng = np.random.default_rng(seed); vs = [np.asarray(v, float) for v in vs]; n = sum(len(v) for v in vs)
    tot = np.zeros(B)
    for v in vs:
        tot += v[rng.integers(0, len(v), (B, len(v)))].sum(1)
    m = np.concatenate(vs).mean(); bm = tot / n
    return m, np.percentile(bm, 2.5), np.percentile(bm, 97.5)


def run(t, proto='FC', m='LightGCN', seeds=SEEDS, out=None):
    out = {} if out is None else out
    pr = lambda *a: print(*a)
    pr(f'\n===== {t} {proto} SBERT - {m}  seeds {seeds}')
    D = {}
    for s in seeds:
        g = world(t, s, 'g10', proto, m); D[(s, 'g')] = g
        for q in Q:
            d = world(t, s, f'sub{q}', proto, m); assert set(d.index) == set(g.index), (s, q); D[(s, q)] = d.loc[g.index]
        D[(s, 'tc')] = world(t, s, 'tc', proto, m).reindex(g.index)
    # per seed table
    neg = 0; changes = []
    for s in seeds:
        row = []
        for q in Q:
            dg = diag(t, s, f'sub{q}_f0')
            kept = np.mean([diag(t, s, f'sub{q}_f{k}')['kept_rows']['10'] for k in range(4)])
            row.append((q, D[(s, q)].mean(), kept / dg['pool_items']))
        ch = D[(s, 100)] - D[(s, 10)]; c = boot(ch); neg += c[0] < 0; changes.append(ch.values)
        # sign change interval
        sc = [f'{row[i][0]}-{row[i+1][0]}% ({row[i][2]:.2f}-{row[i+1][2]:.2f}/item)' for i in range(4) if np.sign(row[i][1]) != np.sign(row[i+1][1])]
        pr(f'  seed {s}: ' + '  '.join(f'q{q}:{v:+.4f}' for q, v, _ in row) + f' | change q100-q10 {fmt(c)} | sign change {sc or "none"}'
           + f' | g {D[(s, "g")].mean():+.4f} | tc {D[(s, "tc")].mean():+.4f}')
        out[(t, proto, m, s)] = {'row': row, 'change': c, 'g': D[(s, 'g')].mean(), 'tc': D[(s, 'tc')].mean(), 'sign': sc,
                                 'q10_vs_g': boot(D[(s, 10)] - D[(s, 'g')])}
    pc = strat(changes)
    share = [np.mean([np.mean([diag(t, s, f'sub{q}_f{k}')['kept_share']['10'] for k in range(4)]) for s in seeds]) for q in Q]
    pooled = [np.concatenate([D[(s, q)].values for s in seeds]).mean() for q in Q]
    rho = spearmanr(share, pooled).correlation
    h8 = (neg >= 4 or len(seeds) < 5) and pc[2] < 0 and rho < 0
    pr(f'  H8: negative in {neg}/{len(seeds)} seeds; pooled change {fmt(pc)}; Spearman(kept share, pooled mean d) = {rho:+.2f}'
       f' over shares {[round(float(x), 3) for x in share]}; pooled means {[round(float(x), 4) for x in pooled]} -> {"SUPPORTED" if h8 else "NOT supported"}')
    tcg = strat([(D[(s, 'tc')] - D[(s, 'g')]).dropna().values for s in seeds])
    per = [boot((D[(s, 'tc')] - D[(s, 'g')]).dropna()) for s in seeds]
    pr(f'  H9: tc - g pooled {fmt(tcg)} -> {"SUPPORTED" if tcg[2] < 0 else "NOT supported"}; per seed ' + ', '.join(fmt(x) for x in per))
    out[(t, proto, m, 'pooled')] = {'neg': neg, 'pc': pc, 'rho': rho, 'share': share, 'pooled': pooled, 'h8': h8, 'tcg': tcg, 'tc_per': per}
    return out


if __name__ == '__main__':
    seeds = tuple(int(x) for x in sys.argv[2].split(',')) if len(sys.argv) > 2 else SEEDS
    res = {}
    for t in ('ab', 'hm'):
        for proto in ('FC', 'CP'):
            run(t, proto, 'LightGCN', seeds, res)
        for m in ('GF-CF', 'MultVAE'):
            run(t, 'FC', m, seeds, res)
    pickle.dump(res, open('/home/claude/v14/anaB.pkl', 'wb'))
