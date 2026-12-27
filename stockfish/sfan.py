
# Stockfish as the judge of 13 public chess networks, against exact endgame tables
import sys,os,pickle,glob,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__))+'/'; C=H+'../chess/'
CN=[f'maia-{r}' for r in range(1100,2000,100)]+['lc0-591226','lc0-703810','lc0-744204','lc0-752187']; N=13; mai=np.arange(9); lc=np.arange(9,13)
def win(x):                                    # ChessBench rule: centipawns to win percentage, mate = 100 or 0
    c,m=x; return (100. if m>0 else 0.) if m is not None else 100/(1+np.exp(-0.00368208*c))
def load(s):
    pos=pickle.load(open(C+s+'.pkl','rb')); R={}
    for f in glob.glob(H+f'out/{s}_?.pkl'): R.update(pickle.load(open(f,'rb')))
    assert len(R)==len(pos); return pos,R
def tops(s,pos):                               # each network's own top move
    f=H+f'top_{s}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    sys.path.insert(0,C); import chess,cz; B=[chess.Board(q[1]) for q in pos]; T=[]
    for n in CN:
        net=cz.Net(C+n+'.pb.gz'); t=[]
        for a in range(0,len(B),256):
            b=B[a:a+256]; p,_=net(cz.encode([([cz.raw(x)],x.turn,x.halfmove_clock) for x in b]))
            for i,x in enumerate(b): mv=list(x.legal_moves); t.append(mv[int(np.argmax(p[i][[cz.midx(m,x.turn) for m in mv]]))].uci())
        T.append(t)
    pickle.dump(T,open(f,'wb')); return T
def grade(pos,R,T):
    n=len(pos); G={k:np.zeros((N,n)) for k in ('ok','A','B','C')}; J=np.zeros((2,n)); aux=np.zeros((4,n))
    for i,(c,f,v) in enumerate(pos):
        q=R[i]; best=max(v.values()); w={m:win(x) for m,x in q['B'].items()}; mx=max(w.values()); tie=[m for m in w if w[m]==mx]; assert set(w)==set(v)
        J[:,i]=v[q['A']]==best,np.mean([v[m]==best for m in tie]); aux[:,i]=best,sum(z==best for z in v.values()),len(tie),len(v)
        for a in range(N): m=T[a][i]; G['ok'][a,i]=v[m]==best; G['A'][a,i]=m==q['A']; G['B'][a,i]=(m in tie)/len(tie); G['C'][a,i]=mx-w[m]<=10
    return G,J,aux
def boot(f,n,B=2000,seed=11):
    r=np.random.default_rng(seed); v=[f(r.integers(0,n,n)) for _ in range(B)]; return f(np.arange(n)),*np.percentile(v,[2.5,97.5])
f1=lambda t:f'{100*t[0]:+.1f} [{100*t[1]:+.1f}, {100*t[2]:+.1f}]'
def lm(X,ix): return X[lc][:,ix].mean()-X[mai][:,ix].mean()
def report(s,sel=None):
    pos,R=load(s); T=tops(s,pos); G,J,aux=grade(pos,R,T)
    for name,k in (('all',np.arange(len(pos))),('won',np.where(aux[0]==1)[0]),('drawn',np.where(aux[0]==0)[0])):
        n=len(k); acc=G['ok'][:,k].mean(1); print(f'== {s} {name} n={n} | right moves median {np.median(aux[1,k])}, legal {aux[3,k].mean():.1f}, Stockfish ties median {np.median(aux[2,k])}, share with ties {np.mean(aux[2,k]>1):.2f} | best move right: A {100*J[0,k].mean():.2f} B {100*J[1,k].mean():.2f}')
        for g in ('ok','A','B','C'):
            X=G[g][:,k]; m=X.mean(1); pr=lambda P:np.mean([np.sign(m[a]-m[b])==np.sign(acc[a]-acc[b]) for a,b in P if acc[a]!=acc[b]]); lv=m-acc
            print(f'  {g:2s} Leela-Maia',f1(boot(lambda ix:lm(X,ix),n)),'| Leela>Maia pairs',round(np.mean([m[a]>m[b] for a in lc for b in mai]),2),'all pairs',round(pr([(a,b) for a in range(N) for b in range(a)]),3),'| levels',(100*m).round(1).tolist(),'| score-true',(100*lv).round(1).min(),(100*lv).round(1).max(),'mean abs',round(100*np.abs(lv).mean(),1))
    return pos,R,T,G,J,aux
if __name__=='__main__':
    for s in sys.argv[1:]: report(s)
