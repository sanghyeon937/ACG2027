
# Plan 7: do the Maia judges still reverse the order with 1,000 and 10,000 visits? Written before the run; tested on the stored 100-visit searches.
import pickle,sys,numpy as np
MA=[f'maia-{k}' for k in range(1100,2000,100)]; LE=['lc0-591226','lc0-703810','lc0-744204','lc0-752187']; NET=MA+LE; J=['maia-1100','maia-1300','maia-1500','maia-1900']
def rec(p): r=pickle.load(open(p,'rb')); return r['R'] if isinstance(r,dict) else r
def base(posf,own):                                 # positions, truth and the move of every network (its most probable move)
    D=pickle.load(open(posf,'rb')); n=len(D); best=np.array([max(d[2].values()) for d in D]); nr=np.array([sum(v==max(d[2].values()) for v in d[2].values()) for d in D]); mv=np.empty((13,n),object); T=np.zeros((13,n))
    for a,x in enumerate(NET):
        R=rec(own(x)); assert len(R)==n
        for i in range(n): q=R[i]; assert sorted(q['mv'])==sorted(D[i][2]); mv[a,i]=q['mv'][int(np.argmax(q['P']))]; T[a,i]=D[i][2][mv[a,i]]==best[i]
    return D,best,nr,mv,T
def score(ix,mv,search,k):                          # search[j]: list over ix of search records; k: which mark. Same move, ties share; a judge never grades itself
    S=np.full((4,13,len(ix)),np.nan); A=np.zeros(4)
    for c,j in enumerate(J):
        for h,i in enumerate(ix):
            q=search[j][h]; N=np.asarray(q['marks'][k][0],float); t=N==N.max(); w=dict(zip(q['mv'],t/t.sum()))
            for a in range(13):
                if NET[a]!=j: S[c,a,h]=w[mv[a,i]]
    return np.nanmean(S,0),S
def summary(S,T,ix,u,B=2000,seed=12):               # u: mask over ix
    ds=100*(S[9:].mean(0)-S[:9].mean(0))[u]; dt=100*(T[9:][:,ix].mean(0)-T[:9][:,ix].mean(0))[u]; m=len(ds); I=np.random.default_rng(seed).integers(0,m,(B,m)); c=lambda d:(d.mean(),*np.percentile(d[I].mean(1),[2.5,97.5]))
    s=S[:,u].mean(1); t=T[:,ix][:,u].mean(1); pr=[(s[l]-s[q])*(t[l]-t[q])>1e-12 for l in range(9,13) for q in range(9) if abs(t[l]-t[q])>1e-12]
    return dict(n=m,true=c(dt),seen=c(ds),pairs=(int(sum(pr)),len(pr)))
def judge_right(ix,D,best,search,k): return [100*np.mean([sum(w*(D[i][2][m]==best[i]) for m,w in zip(q['mv'],(lambda N:(N==N.max())/(N==N.max()).sum())(np.asarray(q['marks'][k][0],float)))) for q,i in zip(search[j],ix)]) for j in J]
f=lambda z:'%+.1f [%+.1f, %+.1f]'%z
