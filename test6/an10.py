
# Own search of the 13 chess networks, drawn and won positions apart. Written before the run on the new positions; tested on the first 2,000 positions.
import pickle,sys,numpy as np
MA=[f'maia-{k}' for k in range(1100,2000,100)]; LE=['lc0-591226','lc0-703810','lc0-744204','lc0-752187']; NET=MA+LE
def rec(p): r=pickle.load(open(p,'rb')); return r['R'] if isinstance(r,dict) else r
def study(posf,paths,B=2000,seed=10):
    D=pickle.load(open(posf,'rb')); n=len(D); best=np.array([max(d[2].values()) for d in D]); nr=np.array([sum(v==max(d[2].values()) for v in d[2].values()) for d in D])
    T=np.zeros((13,n)); S=np.zeros((13,n))
    for a,x in enumerate(NET):
        R=rec(paths[x]); assert len(R)==n
        for i in range(n):
            q=R[i]; v=D[i][2]; assert sorted(q['mv'])==sorted(v); m=int(np.argmax(q['P'])); N=np.asarray(q['marks'][0][0],float); t=N==N.max(); S[a,i]=t[m]/t.sum(); T[a,i]=v[q['mv'][m]]==best[i]
    dt=100*(T[9:].mean(0)-T[:9].mean(0)); ds=100*(S[9:].mean(0)-S[:9].mean(0)); rng=np.random.default_rng(seed); out={}
    parts={'all':best>-9,'drawn':best==0,'won':best==1,'won, 9 or more right':(best==1)&(nr>=9),'drawn, 9 or more right':(best==0)&(nr>=9),'drawn, fewer than 9':(best==0)&(nr<9),'won, fewer than 9':(best==1)&(nr<9)}
    for k,u in parts.items():
        ix=np.flatnonzero(u); m=len(ix); I=rng.integers(0,m,(B,m)); c=lambda d:(d[ix].mean(),*np.percentile(d[ix][I].mean(1),[2.5,97.5])); t=T[:,u].mean(1); s=S[:,u].mean(1)
        pr=[(s[l]-s[q])*(t[l]-t[q])>1e-12 for l in range(9,13) for q in range(9) if abs(t[l]-t[q])>1e-12]
        out[k]=dict(n=m,true=c(dt),own=c(ds),bias=c(ds-dt),pairs=(int(sum(pr)),len(pr)),leela_first=int(sum(s[l]>s[q] for l in range(9,13) for q in range(9))))
    return out
def show(o):
    f=lambda z:'%+.1f [%+.1f, %+.1f]'%z
    for k,v in o.items(): print(f"{k:24s} n={v['n']:4d} true {f(v['true'])} | own {f(v['own'])} | bias {f(v['bias'])} | pairs right {v['pairs'][0]}/{v['pairs'][1]} | Leela first {v['leela_first']}/36")
    c1=o['drawn']['bias'][2]<0; c2=o['won, 9 or more right']['bias'][1]>0 and o['drawn, 9 or more right']['bias'][2]<0
    print('criterion 1 (drawn positions: own search sees less than the true gap):','met' if c1 else 'NOT met'); print('criterion 2 (9 or more right moves: toward Leela in won, toward Maia in drawn positions):','met' if c2 else 'NOT met')
