# Experiment 3: correctly ordered pairs of agents trained by different methods, with one other agent, the most accurate agent or all other agents as judge
# exp3_scores.npz: for each game and rule a 36 x 36 table, agent x judge (nan where an agent would judge itself); agents 0-8 PPO long, 9-17 PPO short, 18-26 AlphaZero-style long, 27-35 short
import os,numpy as np
Z=np.load(os.path.dirname(os.path.abspath(__file__))+'/exp3_scores.npz'); G=dict(pH=range(0,9),pL=range(9,18),zH=range(18,27),zL=range(27,36)); T={g:Z[g+'|truth'] for g in ('c4','ot')}; RULES=('same 100','same 700','tolerance 700','separate','mean loss')
CP=[(x,y) for x in ('zH','zL') for y in ('pH','pL')]
def comp(g): return [(x,y) if T[g][G[x]].mean()>T[g][G[y]].mean() else (y,x) for x,y in CP]                       # the truly better group first
def shares(M,wa,wj):                                                                                              # weights of agents and judges
    n=dict(z=0.,p=0.); d=dict(z=0.,p=0.)
    for g in T:
        for up,lo in comp(g):
            for j in np.flatnonzero(wj[g]):
                a=M[g][G[up],j][:,None]; b=M[g][G[lo],j][None]; ok=~np.isnan(a)&~np.isnan(b); w=np.outer(wa[g][G[up]],wa[g][G[lo]])*wj[g][j]*ok; n[up[0]]+=(w*np.where(ok,(a>b)+.5*(a==b),0)).sum(); d[up[0]]+=w.sum()
    z,p=[100*n[k]/d[k] for k in 'zp']; return z,p,(z+p)/2
def panel(M,wa):
    P={}
    for g in T: ok=~np.isnan(M[g]); P[g]=((np.where(ok,M[g],0)*wa[g]).sum(1)/(ok*wa[g]).sum(1))[:,None]
    return shares(P,wa,{g:np.ones(1) for g in T})
def best(wa): return {g:np.eye(36)[max(np.flatnonzero(wa[g]),key=lambda a:T[g][a])] for g in T}
one={g:np.ones(36) for g in T}; rg=np.random.default_rng(11); W=[]
for _ in range(1500):                                                                                              # training runs drawn again within each group
    w={}
    for g in T:
        w[g]=np.zeros(36)
        for q in G: np.add.at(w[g],rg.choice(np.array(G[q]),9),1)
    W.append(w)
for r in RULES:
    M={g:Z[f'{g}|{r}'] for g in T}; f={'one other agent':lambda w:shares(M,w,w),'most accurate':lambda w:shares(M,w,best(w)),'all others':lambda w:panel(M,w)}
    print('%-14s'%r,' | '.join('%s %.1f %.1f mean %.1f [%.0f, %.0f]'%((k,)+h(one)+tuple(np.percentile([h(w)[2] for w in W],[2.5,97.5]))) for k,h in f.items()))
