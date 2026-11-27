import sys, pickle, json; sys.path.insert(0,'.')
from lib import *
R='/home/claude/v13/res'
out,_=pickle.load(open('final.pkl','rb'))
CF=['BPR-MF','LightGCN','EASE^R','GF-CF','Turbo-CF','MultVAE','ItemCF']
TEX={'EASE^R':r'EASE$^{\mathrm{R}}$'}
def cell(t,dag=True):
    m,lo,hi=t; s=f"{m:+.4f}".replace('+-','-')
    if s.startswith('-'): s='$-$'+s[1:]
    return s+(r'$^{\dagger}$' if (lo>0 or hi<0) else '')
L=[]
# ---- main table: SBERT minus tuned model, FC, at 10 and 100
L.append(r"""\begin{table}[H]
\centering
\caption{SBERT-Text-Tower minus each collaborative baseline tuned separately at each ratio (fixed-candidate NDCG@10, main seed). The last three rows give the change in SBERT-Text-Tower minus LightGCN, GF-CF, or MultVAE at 10\% from global to fold-wise target-only truncation, with each model tuned for 10\% (four folds pooled). ItemCF has no tuned parameters. $^{\dagger}$95\% bootstrap interval over users (2{,}000 resamples) excludes zero.}
\label{tab:tuned}
\footnotesize
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{\textbf{All Beauty}} & \multicolumn{2}{c}{\textbf{Handmade Products}}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
\textbf{Compared with} & $\rho=10\%$ & $\rho=100\%$ & $\rho=10\%$ & $\rho=100\%$\\
\midrule""")
for m in CF:
    L.append(f"{TEX.get(m,m)} & {cell(out[('ab','FC',10)][m])} & {cell(out[('ab','FC',100)][m])} & {cell(out[('hm','FC',10)][m])} & {cell(out[('hm','FC',100)][m])}\\\\")
# H6 rows computed again
def h6(t,m):
    g=wide(load(f'v13b_{t}_pr10',R),10,'FC'); fw=pd.concat([wide(load(f'v13b_{t}_fw10_f{k}',R),10,'FC') for k in range(4)])
    S='SBERT-Text-Tower'; idx=g.index
    return boot((fw[S]-fw[m]).loc[idx]-(g[S]-g[m]))
L.append(r"\midrule")
for m in ['LightGCN','GF-CF','MultVAE']:
    L.append(f"Change, global $\\to$ fold-wise ({m}) & {cell(h6('ab',m))} & -- & {cell(h6('hm',m))} & --\\\\")
L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
open('tab_tuned.tex','w').write('\n'.join(L))
# ---- S11: every ratio, both protocols
S=[r"""\begin{table}[H]
\centering
\caption{SBERT-Text-Tower minus each collaborative baseline tuned separately at each ratio, NDCG@10, at every retention ratio $\rho$ under fixed-candidate (FC) and complete-pool (CP) ranking (main seed; third analysis plan). Each ratio comes from its own run with the ratio list (100, $\rho$); settings as selected under the addendum (File S4). $^{\dagger}$95\% bootstrap interval over users (2{,}000 resamples) excludes zero (unadjusted).}
\label{tab:tunedall}
\footnotesize
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{\textbf{All Beauty}} & \multicolumn{2}{c}{\textbf{Handmade Products}}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
\textbf{Compared with} & $\rho$ (\%) & FC & CP & FC & CP\\
\midrule"""]
for m in CF:
    for i,r in enumerate((10,30,50,70,100)):
        S.append(f"{TEX.get(m,m) if i==0 else ''} & {r} & {cell(out[('ab','FC',r)][m])} & {cell(out[('ab','CP',r)][m])} & {cell(out[('hm','FC',r)][m])} & {cell(out[('hm','CP',r)][m])}\\\\")
    if m!=CF[-1]: S.append(r"\addlinespace")
S.append(r"""\bottomrule
\end{tabular}
\end{table}""")
open('tab_s_tunedall.tex','w').write('\n'.join(S))
# ---- S10: selected settings per ratio
def short(m,c):
    if m in ('LightGCN','BPR-MF'): return f"{c['embedding_dim']}/{c['epochs']}/{c['lr']:g}/{c['reg']:g}"
    if m=='MultVAE': return f"{c['latent_dim']}/{c['epochs']}/{c['beta']:g}"
    if m=='EASE^R': return f"{c['lam']:g}"
    if m=='GF-CF': return f"{c['rank']}/{c['alpha']:g}"
    if m=='Turbo-CF': return f"{c['alpha']:g}/{c['s']:g}"
T=[r"""\begin{table}[H]
\centering
\caption{Settings selected on validation users under the third analysis plan: the setting used in the main text (Paper), the best by the averaged objective over the extended grid (Avg.), and the best at each retention ratio. LightGCN and BPR-MF: embedding size/epochs/learning rate/$L_2$ weight; MultVAE: latent size/epochs/$\beta$; EASE$^{\mathrm{R}}$: $\lambda$; GF-CF: rank/$\alpha$; Turbo-CF: $\alpha$/$s$. Tried: distinct settings evaluated, convergence runs included. Selections follow the addendum to the plan (File S4).}
\label{tab:tunedsel}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccccc}
\toprule
\textbf{Category} & \textbf{Model} & \textbf{Tried} & \textbf{Paper} & \textbf{Avg.} & \textbf{10\%} & \textbf{30\%} & \textbf{50\%} & \textbf{70\%} & \textbf{100\%}\\
\midrule"""]
for c,lab in [('All_Beauty','All Beauty'),('Handmade_Products','Handmade')]:
    sel=json.load(open(f'{R}/logs/v13/{c}_selected.json')); ns=json.load(open(f'{R}/logs/v13b/{c}_selected_v13b.json'))
    grid=pd.read_csv(f'{R}/logs/v13/{c}_grid.csv')
    for i,m in enumerate(['LightGCN','BPR-MF','MultVAE','EASE^R','GF-CF','Turbo-CF']):
        s=ns[m]; tried=grid[grid.method==m].config.nunique()
        T.append(f"{lab if i==0 else ''} & {TEX.get(m,m)} & {tried} & {short(m,sel[m]['paper']['config'])} & {short(m,s['best_avg']['config'])} & " + ' & '.join(short(m,s[f'best_{r}']['config']) for r in (10,30,50,70,100)) + r"\\")
    if c=='All_Beauty': T.append(r"\midrule")
T.append(r"""\bottomrule
\end{tabular}
\end{table}""")
open('tab_s_tunedsel.tex','w').write('\n'.join(T))
# 100% column separately (width): append as note rows
X=[]
for c in ('All_Beauty','Handmade_Products'):
    sel=json.load(open(f'{R}/logs/v13/{c}_selected.json'))
    X.append(c+': '+'; '.join(f"{m} {short(m,sel[m]['best_100']['config'])}" for m in ['LightGCN','BPR-MF','MultVAE','EASE^R','GF-CF','Turbo-CF']))
open('sel100.txt','w').write('\n'.join(X))
# ---- S12 convergence (paper settings)
C=[r"""\begin{table}[H]
\centering
\caption{Validation NDCG@10 (fixed-candidate) of the settings used in the main text, trained for 10 to 320 epochs (third analysis plan); the main text uses 80 epochs.}
\label{tab:conv}
\footnotesize
\begin{tabular}{lllcccccc}
\toprule
\textbf{Category} & \textbf{Model} & $\rho$ (\%) & 10 & 20 & 40 & 80 & 160 & 320\\
\midrule"""]
for c,lab in [('All_Beauty','All Beauty'),('Handmade_Products','Handmade')]:
    g=pd.read_csv(f'{R}/logs/v13/{c}_grid.csv'); sel=json.load(open(f'{R}/logs/v13/{c}_selected.json'))
    first=True
    for m in ['LightGCN','BPR-MF','MultVAE']:
        base=sel[m]['paper']['config']
        for j,r in enumerate((10,50,100)):
            vals=[]
            for ep in (10,20,40,80,160,320):
                cfg=json.dumps({**base,'epochs':ep},sort_keys=True); x=g[(g.method==m)&(g.config==cfg)]
                vals.append(f"{x.iloc[0][f'ndcg10_r{r}']:.4f}" if len(x) else '--')
            C.append(f"{lab if first else ''} & {m if j==0 else ''} & {r} & "+' & '.join(vals)+r"\\"); first=False
    if c=='All_Beauty': C.append(r"\midrule")
C.append(r"""\bottomrule
\end{tabular}
\end{table}""")
open('tab_s_conv.tex','w').write('\n'.join(C))
print(open('tab_tuned.tex').read()); print(open('sel100.txt').read()); print(open('tab_s_conv.tex').read())
