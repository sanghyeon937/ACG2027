# The effect of the value tolerance and of a separate search per move, apart. Uses the data that load_stage of acg.py reads (A, L) and the folder run/ (Rn).
import numpy as np, acg
def ablate(tag,A,L):
    for gm in ('c4','ot'):
        S,D=L[gm,'T']; n=len(S['n']); ix=np.arange(n); N=len(A); z=np.array([a[0]=='z' for a in A]); mv=np.array([D[a]['P'].argmax(1) for a in A]); acc=np.array([(S['v'][ix,m_]==S['best']).mean() for m_ in mv])
        V=[np.fromfile(Rn+f'{gm}{tag}_{a}_{i}_T.force',np.float32).reshape(-1,acg.A_[gm]) for a,i in A]
        def judge(rule):
            Q=np.zeros((N,N))
            for j in range(N):
                if rule[0]=='tree':
                    N_,Q_=D[A[j]]['N'][rule[1]],D[A[j]]['Q'][rule[1]]; X=np.where(N_>0,Q_,-9)
                    if rule[2]=='same': t=N_.argmax(1); Q[j]=[(m_==t).mean() for m_ in mv]
                    elif rule[2]=='tie':
                        mx=N_.max(1); w=(N_==mx[:,None]).sum(1); Q[j]=[((N_[ix,m_]==mx)/w).mean() for m_ in mv]
                    else: Q[j]=[(X[ix,m_]>=X.max(1)-rule[2]).mean() for m_ in mv]
                else:
                    v=V[j]
                    if rule[2]=='same': t=v.argmax(1); Q[j]=[(m_==t).mean() for m_ in mv]
                    else: Q[j]=[(v[ix,m_]>=v.max(1)-rule[2]).mean() for m_ in mv]
            d=np.diag(Q); o=np.array([np.delete(Q[:,j],j).mean() for j in range(N)]); return d,o
        print('=====',gm,tag or '128','truth',f3(acg.welch(acc[z],acc[~z])))
        for nme,r in (('one tree 100, same move',('tree',0,'same')),('one tree 100, same move, visit ties shared',('tree',0,'tie')),('one tree 100, gap .1',('tree',0,.1)),('one tree 1000, same move',('tree',1,'same')),('one tree 1000, gap .1',('tree',1,.1)),('each move, same move',('all',0,'same')),*[(f'each move, gap {e}',('all',0,e)) for e in (.02,.05,.1,.2,.3)]):
            d,o=judge(r); print(f'{nme:44s} self {f3(acg.welch(d[z],d[~z]))} pairs {pr(d[z],d[~z]):.2f} level {100*(d-acc)[~z].mean():+.1f}/{100*(d-acc)[z].mean():+.1f} | outside {f3(acg.welch(o[z],o[~z]))} pairs {pr(o[z],o[~z]):.2f}')
