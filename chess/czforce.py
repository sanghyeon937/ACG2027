
import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.nice(5)
import numpy as np,chess,cz
net,posf,out,sims=sys.argv[1:5]; sims=int(sims); D=pickle.load(open(posf,'rb')); n=cz.Net(net); ch=[]; V=[]
for i,(c,f,v) in enumerate(D):
    b=chess.Board(f); V.append([None]*b.legal_moves.count())
    for k,m in enumerate(b.legal_moves):
        d=b.copy(stack=False); d.push(m)
        if d.is_checkmate(): V[i][k]=1.0
        elif d.is_stalemate() or d.is_insufficient_material(): V[i][k]=0.0
        else: ch.append((i,k,d))
R=cz.run(n,[x[2] for x in ch],sims,{sims})
for (i,k,_),r in zip(ch,R): N,Q=r['marks'][0]; V[i][k]=-float((N*np.where(N>0,Q,0)).sum()/N.sum())
pickle.dump(V,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
