
# Analysis of self grading and grading by other agents (Connect Four 7x6, Othello 6x6)
import numpy as np, pandas as pd, math, pathlib
from scipy import stats
A_={'c4':7,'ot':36}; FE=('s','g','h','r')
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def sig(z): return 1/(1+np.exp(-np.clip(z,-35,35)))
def logit(X,y,l2,it=60):
    m,s=X.mean(0),X.std(0)+1e-9; Z=np.c_[(X-m)/s,np.ones(len(X))]; w=np.zeros(Z.shape[1]); R=np.eye(len(w))*l2*len(X); R[-1,-1]=0
    for _ in range(it):
        p=sig(Z@w); d=np.linalg.solve((Z*(p*(1-p)+1e-6)[:,None]).T@Z+R,Z.T@(p-y)+R@w); w-=d
        if abs(d).max()<1e-8: break
    return lambda X2:sig(np.c_[(X2-m)/s,np.ones(len(X2))]@w)
def ece(p,y,b=15): k=np.minimum((p*b).astype(int),b-1); return sum(abs(p[k==j].sum()-y[k==j].sum()) for j in range(b))/len(p)
def cal(c,y): f=logit(lg(c)[:,None],np.asarray(y,float),1e-6); return lambda c2:f(lg(c2)[:,None])
def rset(p,g): P=np.fromfile(p,dtype=np.uint8).reshape(-1,72); I=P[:,16:32].copy().view(np.int32); return dict(n=I[:,0],nopt=I[:,1],nleg=I[:,2],best=I[:,3],v=P[:,32:72].copy().view(np.int8)[:,:A_[g]])
def rdump(p,g): A=A_[g]; z=np.fromfile(p,dtype=np.float32).reshape(-1,A*5); return dict(P=z[:,:A],N=(z[:,A:2*A],z[:,3*A:4*A]),Q=(z[:,2*A:3*A],z[:,4*A:5*A]))
def pack(S,ag,jd,b):                          # one agent's top move graded by one judge's search
    ix=np.arange(len(S['n'])); a=ag['P'].argmax(1); N,Q=jd['N'][b],jd['Q'][b]; t=N.argmax(1); mx=np.where(N>0,Q,-9).max(1); na=N[ix,a]; T=N.sum(1)
    return dict(conf=ag['P'].max(1).astype(float),ok=S['v'][ix,a]==S['best'],s=t==a,g=np.minimum(np.where(na>0,mx-Q[ix,a],2),2),h=na/T,r=(N*np.where(N>0,Q,0)).sum(1)/T,jok=S['v'][ix,t]==S['best'])
def feats(d,i=slice(None)): return np.c_[tuple(np.asarray(d[u],float)[i] for u in FE)]
def cross(S,D,game,ags):                      # every judge grades every agent
    multi=S['nopt']>1; R=[]
    for jg in ags:
        for b in (0,1):
            for a in ags:
                d=pack(S,D[a],D[jg],b); ok,s=d['ok'],d['s']
                R.append(dict(game=game,b=(100,1000)[b],judge=jg[0],ji=jg[1],agent=a[0],ai=a[1],rel='self' if a==jg else 'outside',acc=ok.mean(),agree=s.mean(),jacc=d['jok'].mean(),U=(~ok&s).mean(),D=(ok&~s).mean(),Dtie=(ok&~s&multi).mean(),tie=s[ok&multi].mean(),uniq=s[ok&~multi].mean(),wrongsame=s[~ok].mean(),conf=d['conf'].mean()))
    R=pd.DataFrame(R); R['signed']=R.agree-R.acc; return R
def fixes(S,E,D,DE,game,ags,seed,ns=(100,300),draws=20,outside=True):   # accuracy estimates and calibration error after correcting the judge with solved late positions
    h=len(S['n'])//2; R=[]
    for q,a in enumerate(ags):
        js=[('self',a)]+([(f'outside-{k}',next(x for x in ags if x[0]==k and x!=a and x[1]%len([y for y in ags if y[0]==k])==(a[1]+1)%len([y for y in ags if y[0]==k]))) for k in 'pz'] if outside else [])
        for rel,j in js:
            T=pack(S,D[a],D[j],0); L=pack(E,DE[a],DE[j],0); y=T['ok'][h:].astype(float); c=T['conf'][h:]; ca=T['conf'][:h]; acc=T['ok'].mean(); FT=feats(T); FL=feats(L); lo=L['ok'].astype(float)
            def add(m,n,r,p,est): hi=p>=.9; R.append(dict(game=game,agent=a[0],ai=a[1],judge=rel,method=m,n=n,draw=r,ece=ece(p,y),signed=p.mean()-y.mean(),est=est,acc=acc,say=p[hi].mean() if hi.sum()>50 else np.nan,real=y[hi].mean() if hi.sum()>50 else np.nan,cover=hi.mean()))
            add('search',0,0,cal(ca,T['s'][:h])(c),T['s'].mean()); add('tolerance',0,0,cal(ca,T['g'][:h]<=.1)(c),(T['g']<=.1).mean())
            if rel=='self':
                T2=pack(S,D[a],D[j],1); add('search1000',0,0,cal(ca,T2['s'][:h])(c),T2['s'].mean()); add('oracle',0,0,cal(ca,T['ok'][:h])(c),acc)
            rng=np.random.default_rng([seed,q])
            for n in ns:
                for r in range(draws):
                    i=rng.permutation(len(lo))[:n]; ok=lo[i]
                    if ok.min()==ok.max(): continue
                    f=logit(FL[i],ok,1e-2); add('fix',n,r,cal(ca,f(FT[:h]))(c),f(FT).mean())
                    if rel=='self': add('late only',n,r,cal(L['conf'][i],ok)(c),ok.mean())
    return pd.DataFrame(R)
def welch(z,p):                                # difference AZ - PPO with a 95% interval; one training run is one sample
    z,p=np.asarray(z,float),np.asarray(p,float); vz,vp=z.var(ddof=1)/len(z),p.var(ddof=1)/len(p); d=z.mean()-p.mean(); df=(vz+vp)**2/(vz**2/(len(z)-1)+vp**2/(len(p)-1)); h=stats.t.ppf(.975,df)*math.sqrt(vz+vp); return d,d-h,d+h
def one(x): x=np.asarray(x,float); h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)); return x.mean(),x.mean()-h,x.mean()+h
f3=lambda t,s=100:f'{s*t[0]:+.1f} [{s*t[1]:+.1f}, {s*t[2]:+.1f}]'
def summary(K,F,out=print):
    for g in K.game.unique():
        q=K[(K.game==g)&(K.b==100)]; se=q[q.rel=='self'].set_index(['agent','ai']).sort_index(); o=q[q.rel=='outside']; om=o.groupby(['agent','ai']).mean(numeric_only=True)
        s1=K[(K.game==g)&(K.b==1000)&(K.rel=='self')].set_index(['agent','ai']).sort_index()
        dz=lambda t,c:welch(t.loc['z'][c],t.loc['p'][c]); pr=lambda z,p:float((np.asarray(z)[:,None]>np.asarray(p)[None]).mean())
        po=np.mean([pr(e[e.agent=='z'].agree,e[e.agent=='p'].agree) for _,e in o.groupby(['judge','ji'])])
        out(f'[{g}] true AZ-PPO',f3(dz(se,'acc')),'| self',f3(dz(se,'agree')),'pairs right',pr(se.loc['z'].agree,se.loc['p'].agree),'| self 1000',f3(dz(s1,'agree')),pr(s1.loc['z'].agree,s1.loc['p'].agree),'| outside',f3(dz(om,'agree')),round(po,3),'| true pairs',pr(se.loc['z'].acc,se.loc['p'].acc))
        for k in 'pz':
            b=o[o.agent==k]; out('   agent',k,'acc',f3(one(se.loc[k].acc)),'conf',f3(one(se.loc[k].conf)),'self signed',f3(one(se.loc[k].signed)),'outside signed by judge p/z',*[f3(one(b[b.judge==j].groupby('ai').signed.mean())) for j in 'pz'],'| tie self-outside',f3(one(se.loc[k].tie-om.loc[k].tie)),'| shared mistake self-outside',f3(one(se.loc[k].wrongsame-om.loc[k].wrongsame)))
        if F is None: continue
        z=F[F.game==g]
        for jd in z.judge.unique():
            for (m,n),e in z[z.judge==jd].groupby(['method','n'],sort=False):
                a=e.groupby(['agent','ai']).mean(numeric_only=True); sg=np.mean([pr(x[x.agent=='z'].est,x[x.agent=='p'].est) for _,x in e.groupby('draw')]); out(f'   {jd:10s} {m:10s} n={n:<4d} AZ-PPO',f3(dz(a,'est')),'pairs',round(sg,2),'ECE p',f3(one(a.loc['p'].ece)),'z',f3(one(a.loc['z'].ece)),'est-acc p/z',round(100*(a.loc['p'].est-a.loc['p'].acc).mean(),1),round(100*(a.loc['z'].est-a.loc['z'].acc).mean(),1))
