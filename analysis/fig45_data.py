import sys, json, csv, pickle; sys.argv=['x','/home/claude/v14/resB']; sys.path.insert(0,'/home/claude/v14')
from anaB import *
out={}
for t in ('ab','hm'):
    seeds={}; pooledv={q:[] for q in Q}; xs={q:[] for q in Q}
    for s in SEEDS:
        g=world(t,s,'g10','FC','LightGCN'); row=[]
        for q in Q:
            d=world(t,s,f'sub{q}','FC','LightGCN').loc[g.index]; pooledv[q].append(d.values)
            x=np.mean([diag(t,s,f'sub{q}_f{k}')['kept_rows']['10'] for k in range(4)])/diag(t,s,f'sub{q}_f0')['pool_items']
            row.append((x,float(d.mean()))); xs[q].append(x)
        seeds[s]=row
    gl=[world(t,s,'g10','FC','LightGCN').values for s in SEEDS]
    dg0=diag(t,2026,'g10'); gx=dg0['kept_rows']['10']/dg0['pool_items']
    pooled=[(float(np.mean(xs[q])),*map(float,strat(pooledv[q]))) for q in Q]
    tc=[]
    for k in range(4):
        root,run=name(t,2026,f'tc_f{k}'); w=wide(load(run,root),10,'FC'); d=w[S]-w['LightGCN']; dd=diag(t,2026,f'tc_f{k}')
        tc.append((dd['kept_rows']['10']/dd['pool_items'],*map(float,boot(d))))
    out[t]={'seeds':seeds,'pooled':pooled,'global':(gx,*map(float,strat(gl))),'tc':tc}
json.dump(out,open('/home/claude/ms14/figs/fig4_numbers.json','w'),indent=1)
r=pickle.load(open('/home/claude/v14/anaB.pkl','rb'))
bl={row[0]:list(map(float,row[1:])) for row in csv.reader(open('/home/claude/v14/v14B_blair.csv'))}
H10={}
import pandas as pd
sys.path.insert(0,'/home/claude/v13/ana'); import lib
for t in ('ab','hm'):
    g=lib.wide(lib.load(f'v13b_{t}_pr10','/home/claude/v13/res'),10,'FC'); fw=pd.concat([lib.wide(lib.load(f'v14_{t}_fwt_f{k}','/home/claude/v14/resA'),10,'FC') for k in range(4)])
    H10[t]=list(map(float,lib.boot((fw[S]-fw['LightGCN']).loc[g.index]-(g[S]-g['LightGCN']))))
forest={'ab':[('Fold-wise vs global truncation, five seeds (H1)',[-0.1709,-0.1826,-0.1585]),
              ('Density series $q$ = 0.1 to 1.0, five seeds (H8)',list(map(float,r[('ab','FC','LightGCN','pooled')]['pc']))),
              ('Same, BLaIR-Text-Tower as text ranker',bl['v14B|blair|ab|pooled']),
              ('LightGCN tuned for 10% under global truncation (H6)',[-0.1271,-0.1528,-0.1009]),
              ('LightGCN tuned within the fold-wise design (H10)',H10['ab']),
              ('Time cut vs global truncation, five seeds (H9)',list(map(float,r[('ab','FC','LightGCN','pooled')]['tcg'])))],
        'hm':[('Fold-wise vs global truncation, five seeds (H1)',[-0.1477,-0.1605,-0.1348]),
              ('Density series $q$ = 0.1 to 1.0, five seeds (H8)',list(map(float,r[('hm','FC','LightGCN','pooled')]['pc']))),
              ('Same, BLaIR-Text-Tower as text ranker',bl['v14B|blair|hm|pooled']),
              ('LightGCN tuned for 10% under global truncation (H6)',[-0.1186,-0.1478,-0.0889]),
              ('LightGCN tuned within the fold-wise design (H10)',H10['hm']),
              ('Time cut vs global truncation, five seeds (H9)',list(map(float,r[('hm','FC','LightGCN','pooled')]['tcg'])))]}
json.dump(forest,open('/home/claude/ms14/figs/fig5_numbers.json','w'),indent=1)
for t in forest: print(t,[(a[:20],[round(x,4) for x in b]) for a,b in forest[t]])
print(out['ab']['pooled']); print(out['ab']['global'], out['ab']['tc'])
