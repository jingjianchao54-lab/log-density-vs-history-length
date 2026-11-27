import sys, json; sys.path.insert(0,'.')
from lib import *
import pandas as pd
R13='/home/claude/v13/res'; R14='/home/claude/v14/resA'; S='SBERT-Text-Tower'
CF=['BPR-MF','LightGCN','EASE^R','GF-CF','Turbo-CF','MultVAE']
NM={'EASE^R':'EASE$^{\\mathrm{R}}$'}
def cfg(m,c):
    if m in ('BPR-MF','LightGCN'): return f"{c['embedding_dim']}/{c['epochs']}/{c['lr']:g}/{c['reg']:g}"
    if m=='MultVAE': return f"{c['latent_dim']}/{c['epochs']}/{c['beta']:g}"
    if m=='EASE^R': return f"{c['lam']:g}"
    if m=='GF-CF': return f"{c['rank']}/{c['alpha']:g}"
    return f"{c['alpha']:g}/{c['s']:g}"
def num(x): return f"{x:+.4f}".replace('-','$-$')
def cell(v): return num(v[0])+('$^{\\dagger}$' if v[1]>0 or v[2]<0 else '')
L=[]
for c,t,lab in (('All_Beauty','ab','All Beauty'),('Handmade_Products','hm','Handmade Products')):
    a=json.load(open(f'{R14}/logs/v14/{c}_fw_selected.json')); b=json.load(open(f'{R13}/logs/v13b/{c}_selected_v13b.json'))
    for i,m in enumerate(CF):
        fb=a['selected'][m]; gb=b[m]['best_10']
        L.append(f"{lab if i==0 else ''} & {NM.get(m,m)} & {cfg(m,gb['config'])} & {cfg(m,fb['config'])} & {fb['fw_r10']:.4f}\\\\")
    L.append('\\midrule')
s14=r"""\begin{table}[H]
\centering
\caption{Settings selected within the fold-wise design (fourth analysis plan, File S5), next to the settings selected for 10\% under global truncation (third plan with its addendum). Validation users keep their 10\% histories and every other user the full training history; the last column gives the validation NDCG@10 (fixed-candidate) of the selected setting in this log. Settings: BPR-MF and LightGCN, size/epochs/learning rate/$L_2$; MultVAE, latent size/epochs/$\beta$; EASE$^{\mathrm{R}}$, $\lambda$; GF-CF, rank/$\alpha$; Turbo-CF, $\alpha$/$s$.}
\label{tab:fwsel}
\footnotesize
\begin{tabular}{llccc}
\toprule
\textbf{Category} & \textbf{Model} & \textbf{Global, 10\%} & \textbf{Fold-wise design} & \textbf{Validation}\\
\midrule
"""+'\n'.join(L[:-1])+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
L=[]
for t,lab in (('ab','All Beauty'),('hm','Handmade Products')):
    W={}
    for p in ('FC','CP'):
        g=wide(load(f'v13b_{t}_pr10',R13),10,p)
        fw=pd.concat([wide(load(f'v14_{t}_fwt_f{k}',R14),10,p) for k in range(4)])
        fw13=pd.concat([wide(load(f'v13b_{t}_fw10_f{k}',R13),10,p) for k in range(4)])
        W[p]=(g,fw,fw13)
    for i,m in enumerate(CF):
        cells=[]
        for p in ('FC','CP'):
            g,fw,fw13=W[p]
            cells+= [cell(boot((fw13[S]-fw13[m]).loc[g.index]-(g[S]-g[m]))), cell(boot((fw[S]-fw[m]).loc[g.index]-(g[S]-g[m])))]
        L.append(f"{lab if i==0 else ''} & {NM.get(m,m)} & "+' & '.join(cells)+'\\\\')
    L.append('\\midrule')
s15=r"""\begin{table}[H]
\centering
\caption{Change in SBERT-Text-Tower minus each baseline at 10\% from global to fold-wise target-only truncation (four folds pooled, seed 2026). ``Third plan'': each baseline at its 10\% setting under global truncation in both designs. ``Fourth plan'': in the fold-wise design, each baseline at the setting of Table~\ref{tab:fwsel}. FC, fixed-candidate; CP, complete-pool ranking. $^{\dagger}$95\% bootstrap interval over users (2{,}000 resamples) excludes zero.}
\label{tab:fwchange}
\footnotesize
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{\textbf{FC}} & \multicolumn{2}{c}{\textbf{CP}}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
\textbf{Category} & \textbf{Model} & \textbf{Third plan} & \textbf{Fourth plan} & \textbf{Third plan} & \textbf{Fourth plan}\\
\midrule
"""+'\n'.join(L[:-1])+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
open('tab_s14.tex','w').write(s14); open('tab_s15.tex','w').write(s15); print(s14); print(s15)
