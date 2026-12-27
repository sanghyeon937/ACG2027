
# The five criteria for the new 2,000 chess positions (plan 5). Written so that it uses none of the earlier scoring functions; it is also run on the old set as a test.
import pickle,sys,numpy as np
NM=[f'maia-{k}00' for k in range(11,20)]+['lc0-591226','lc0-703810','lc0-744204','lc0-752187']; M4=['maia-1100','maia-1300','maia-1500','maia-1900']
def study(D,top,own,sep,flat,B=2000,seed=1):
    n=len(D); L=np.arange(9,13); M=np.arange(9); out={}
    val=[]; mv=np.zeros((13,n),int)
    for i in range(n):
        order=top[NM[0]][i]['mv']; r=D[i][2]; assert sorted(order)==sorted(r); val.append(np.array([r[m] for m in order]))
        for a,x in enumerate(NM): assert top[x][i]['mv']==order; mv[a,i]=int(np.argmax(top[x][i]['P']))
    right=np.array([[val[i][mv[a,i]]==val[i].max() for i in range(n)] for a in range(13)],float); nright=np.array([(v==v.max()).sum() for v in val])
    def panel(score):                                   # score(judge)->13 x n; a judge never grades itself
        num=np.zeros((13,n)); den=np.zeros(13)
        for j in M4:
            s=score(j); use=np.array([x!=j for x in NM]); num[use]+=s[use]; den[use]+=1
        return num/den[:,None]
    def same(R,k): 
        s=np.zeros((13,n))
        for i in range(n): N=np.asarray(R[i]['marks'][k][0]); t=N==N.max(); s[:,i]=np.where(t[mv[:,i]],1/t.sum(),0)
        return s
    def tol(R,k,w=.1):
        s=np.zeros((13,n))
        for i in range(n):
            N,Q=map(np.asarray,R[i]['marks'][k]); lead=np.flatnonzero(N==N.max())
            for a in range(13): m=mv[a,i]; s[a,i]=np.mean([N[m]>0 and Q[b]-Q[m]<=w for b in lead])
        return s
    S={'exact':right}
    if own: S['same move, 100']=panel(lambda j:same(own[j]['R'] if isinstance(own[j],dict) else own[j],0))
    if flat: S['equal prob., tolerance, 500']=panel(lambda j:tol(flat[j],-1)); S['equal prob., same move, 500']=panel(lambda j:same(flat[j],-1))
    if sep:
        S['separate, 25 per move']=panel(lambda j:np.array([[sep[j][i][mv[a,i]]>=max(sep[j][i])-.1 for i in range(n)] for a in range(13)],float))
        S['mean loss (x100)']=-panel(lambda j:np.array([[max(sep[j][i])-sep[j][i][mv[a,i]] for i in range(n)] for a in range(13)]))
    rng=np.random.default_rng(seed); I=rng.integers(0,n,(B,n)); W=np.array([np.bincount(i,minlength=n) for i in I])/n                      # weights of the positions in each resample
    def gap(X,u=None):
        d=100*(X[L].mean(0)-X[M].mean(0)); u=np.ones(n,bool) if u is None else u; w=W[:,u]; b=(w*d[u]).sum(1)/w.sum(1); return d[u].mean(),*np.percentile(b,[2.5,97.5])
    acc=right.mean(1); T=np.array([[acc[l]-acc[m] for m in M] for l in L]); BR=np.array([right@w for w in W]); lo,hi=np.percentile(BR[:,L][:,:,None]-BR[:,M][:,None,:],[2.5,97.5],axis=0); clear=(lo>0)|(hi<0)
    def ranks(x): x=np.round(x,12); return np.array([(x<v).sum()+((x==v).sum()+1)/2 for v in x])
    for k,X in S.items():
        s=X.mean(1); G=np.array([[s[l]-s[m] for m in M] for l in L]); ok=np.sign(np.round(G,12))==np.sign(np.round(T,12)); rho=np.corrcoef(ranks(s),ranks(acc))[0,1]
        out[k]=dict(gap=gap(X),pairs=int(ok.sum()),clear=int(ok[clear].sum()),rho=rho,one=gap(X,nright==1),more=gap(X,nright>1),mean=(100*s).round(2).tolist())
    out['info']=dict(n=n,leela_first=int((T>0).sum()),clear=int(clear.sum()),clear_leela=int((T[clear]>0).sum()),ties=int((T==0).sum()),one=int((nright==1).sum()),several=round(100*(nright>1).mean(),1),random=round(100*np.mean([(v==v.max()).mean() for v in val]),1),legal=round(np.mean([len(v) for v in val]),1),nright=round(nright.mean(),1),acc=(100*acc).round(2).tolist())
    return out,S,right,nright,mv,val
