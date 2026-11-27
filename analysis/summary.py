import sys, pickle, json, csv, glob; sys.path.insert(0,'.')
from lib import *
R='/home/claude/v13/res'
rows=[]
def add(tag,*vals): rows.append([tag]+[float(v) for v in vals])
# every run x ratio x protocol: method means and all pairwise SBERT/BLaIR/Pop diffs with CIs
runs=sorted({p.split('/')[-4] for p in glob.glob(f'{R}/output/v13*/*/artifacts/baseline_fairness_per_user.csv')})
S='SBERT-Text-Tower'
for run in runs:
    d=load(run,R)
    for r in sorted(d.ratio.unique()):
        for proto in ('FC','CP'):
            w=wide(d,r,proto)
            for m in w.columns: add(f'{run}|{r}|{proto}|mean|{m}', w[m].mean())
            for base in (S,'BLaIR-Text-Tower'):
                for m in w.columns:
                    if m!=base: add(f'{run}|{r}|{proto}|{base}-{m}', *boot(w[base]-w[m]))
            for m in w.columns:
                if m!='Popularity': add(f'{run}|{r}|{proto}|{m}-Pop', *boot(w[m]-w['Popularity']))
# H6 contrasts (v13 and v13b)
for pre in ('v13','v13b'):
    for t in ('ab','hm'):
        for proto in ('FC','CP'):
            g=wide(load(f'{pre}_{t}_pr10',R),10,proto); fw=pd.concat([wide(load(f'{pre}_{t}_fw10_f{k}',R),10,proto) for k in range(4)])
            for m in ['LightGCN','GF-CF','MultVAE','BPR-MF','EASE^R','Turbo-CF']:
                add(f'{pre}|{t}|{proto}|H6|{m}', *boot((fw[S]-fw[m]).loc[g.index]-(g[S]-g[m])))
                add(f'{pre}|{t}|{proto}|fw|{m}', *boot((fw[S]-fw[m]).loc[g.index]), fw[m].mean())
# grid values
for c in ('All_Beauty','Handmade_Products'):
    for rr in csv.DictReader(open(f'{R}/logs/v13/{c}_grid.csv')):
        add(f'grid|{c}|{rr["method"]}|{rr["config"]}', *[rr[k] for k in rr if k.startswith('ndcg10') or k=='avg_ndcg10'])
with open('v13_summary.csv','w',newline='') as fh:
    w=csv.writer(fh); [w.writerow(r) for r in rows]
print(len(rows))
