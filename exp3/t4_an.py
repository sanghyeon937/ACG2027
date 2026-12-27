
# analysis for the pre-written plan criteria/plans_ko/plan3_experiment3.md; written before any score of the 72 agents was read
import numpy as np,sys,os,pickle
from scipy import stats
sys.path.insert(0,os.environ.get('ACGDIR','.')); import acg
def ci(a,b):                       # mean(a)-mean(b) with a Welch 95% interval, in points
    a,b=np.asarray(a,float),np.asarray(b,float); r=stats.ttest_ind(a,b,equal_var=False).confidence_interval(.95); return 100*(a.mean()-b.mean()),100*r.low,100*r.high
def rd(p,g): A=acg.A_[g]; z=np.fromfile(p,'<f4').reshape(-1,3*A); return dict(P=z[:,:A],N=z[:,A:2*A],Q=z[:,2*A:3*A])
def tie(N,own): r=np.arange(len(N)); mx=N.max(1); return (N[r,own]==mx)/(N==mx[:,None]).sum(1)
def right(N,S): m=N==N.max(1,keepdims=True); return ((m&(S['v']==S['best'][:,None])).sum(1)/m.sum(1)).mean()
def load(g,R,O,cnt=9):
    S=acg.rset(R+g+'_T.set',g); E=acg.rset(R+g+'_E.set',g); r=np.arange(len(S['n'])); A=[]
    for k in 'pz':
        for l in 'HL':
            for i in range(1,cnt+1):
                b=O+f'{g}_{k}{l}_{i}'; own=rd(b+'.own',g); late=rd(b+'.late',g); fl=rd(b+'.flat',g); F=np.fromfile(b+'.force','<f4').reshape(-1,acg.A_[g]); assert len(F)==len(r)==len(fl['P']) and np.array_equal(own['P'].argmax(1),fl['P'].argmax(1))
                mv=own['P'].argmax(1); d=lambda x:dict(P=x['P'],N=[x['N']],Q=[x['Q']]); T_=acg.pack(S,d(own),d(own),0); L_=acg.pack(E,d(late),d(late),0); FT,FL,ok=acg.feats(T_),acg.feats(L_),L_['ok'].astype(float); rg=np.random.default_rng([77,ord(k),ord(l),i]); est=[]
                for _ in range(20):
                    q=rg.permutation(len(ok))[:300]
                    if ok[q].min()<ok[q].max(): est.append(acg.logit(FL[q],ok[q],1e-2)(FT).mean())
                A.append(dict(k=k,l=l,i=i,mv=mv,acc=(S['v'][r,mv]==S['best']).mean(),conf=own['P'].max(1).mean(),N=own['N'],U=fl['N'],F=F,fix=float(np.mean(est)),jr=right(own['N'],S),ju=right(fl['N'],S)))
    return S,A
W={'same move':lambda j,m:tie(j['N'],m).mean(),'no preference':lambda j,m:tie(j['U'],m).mean(),'each move':lambda j,m:(j['F'][np.arange(len(m)),m]>=j['F'].max(1)-.1).mean()}
def table(A):
    M={w:np.array([[f(j,a['mv']) for j in A] for a in A]) for w,f in W.items()}; n=len(A); X={'truth':np.array([a['acc'] for a in A]),'self + 300 late answers':np.array([a['fix'] for a in A])}
    for w in W: X['self, '+w]=np.diag(M[w]); X['others, '+w]=(M[w].sum(1)-np.diag(M[w]))/(n-1)
    for w in W:
        for k in 'pz': X[f'others ({k}), '+w]=np.array([np.mean([M[w][a,j] for j in range(n) if A[j]['k']==k and j!=a]) for a in range(n)])
    return X
def sel(A,k,l): return np.array([a['k']==k and a['l']==l for a in A])
def compare(X,s1,s2):              # group 1 minus group 2 for every method: score gap, bias, pairs with the right order
    t=X['truth']; sg=np.sign(t[s1].mean()-t[s2].mean()); out={}
    for m,x in X.items(): out[m]=dict(gap=ci(x[s1],x[s2]),bias=ci((x-t)[s1],(x-t)[s2]),pairs=int(((x[s1][:,None]-x[s2][None])*sg>0).sum()),of=int(s1.sum()*s2.sum()))
    return out
