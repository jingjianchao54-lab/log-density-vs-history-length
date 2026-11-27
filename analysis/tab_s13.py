import json, sys; sys.path.insert(0,'.')
from lib import *
R='/home/claude/v13/res'; S='SBERT-Text-Tower'
def cfg(m,c):
    if m=='MultVAE': return f"{c['latent_dim']}/{c['epochs']}/{c['beta']:g}"
    return f"{c['embedding_dim']}/{c['epochs']}/{c['lr']:g}/{c['reg']:g}"
def cell(run,r,m):
    w=wide(load(run,R),r,'FC'); v=boot(w[S]-w[m])
    s=f"{v[0]:+.4f}".replace('-','$-$'); return s+('$^{\\dagger}$' if v[1]>0 or v[2]<0 else '')
lines=[]
for c,t,lab in (('All_Beauty','ab','All Beauty'),('Handmade_Products','hm','Handmade')):
    a=json.load(open(f'{R}/logs/v13/{c}_selected.json')); b=json.load(open(f'{R}/logs/v13b/{c}_selected_v13b.json'))
    first=True
    for m in ('LightGCN','BPR-MF','MultVAE'):
        for k,key,r,name in (('best_avg','avg',10,'Avg.'),('best_10','pr10',10,'10\\%'),('best_30','pr30',30,'30\\%'),('best_50','pr50',50,'50\\%')):
            ca=a[m][k]['config']; cb=b[m][k]['config']
            if ca==cb: continue
            mm=m
            lines.append(f"{lab if first else ''} & {mm} & {name} & {cfg(m,ca)} & {cfg(m,cb)} & {cell(f'v13_{t}_{key}',r,m)} & {cell(f'v13b_{t}_{key}',r,m)}\\\\")
            first=False
    lines.append('\\midrule')
lines=lines[:-1]
tex=r"""\begin{table}[H]
\centering
\caption{Selections changed by the addendum to the third analysis plan (File S4), with SBERT-Text-Tower minus the model on the test users (fixed-candidate NDCG@10) under the uncorrected and the corrected setting. The difference is taken at the ratio of the objective; for the averaged objective, at 10\%. Settings as in Table~\ref{tab:tunedsel}. $^{\dagger}$95\% bootstrap interval over users (2{,}000 resamples) excludes zero.}
\label{tab:dev}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lllcccc}
\toprule
\textbf{Category} & \textbf{Model} & \textbf{Objective} & \textbf{Uncorrected} & \textbf{Corrected} & \textbf{Diff., uncorr.} & \textbf{Diff., corr.}\\
\midrule
"""+'\n'.join(lines)+r"""
\bottomrule
\end{tabular}
\end{table}
"""
open('tab_s_dev.tex','w').write(tex); print(tex)
