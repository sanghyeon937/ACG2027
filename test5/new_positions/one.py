
import sys,os,pickle,zlib; C,T8,name,kind=sys.argv[1:5]; sys.path.insert(0,C); os.nice(3)
import numpy as np,chess,cz
D=pickle.load(open(C+'ord3.pkl','rb')); B=[chess.Board(q[1]) for q in D]; net=cz.Net(C+name+'.pb.gz'); out=T8+f'{kind}_{name}.pkl'
if kind=='top':                                   # network probabilities of every legal move, no search
    R=[]
    for s in range(0,len(B),256):
        bs=B[s:s+256]; p,v=net(cz.encode([([cz.raw(b)],b.turn,b.halfmove_clock) for b in bs]))
        for i,b in enumerate(bs): mv=list(b.legal_moves); R.append(dict(mv=[m.uci() for m in mv],P=cz.softm(p[i][[cz.midx(m,b.turn) for m in mv]],1.0),v=float(v[i])))
else:                                             # equal probabilities (0.1% random differences) at every node, 500 visits
    rg=np.random.default_rng(zlib.crc32((name+'-new').encode())); old=cz.softm
    def sm(l,t):
        if t==1.0: return old(l,t)
        p=1+1e-3*rg.random(len(l)); return p/p.sum()
    cz.softm=sm; R=cz.run(net,B,500,{100,500},temp=2.0)
pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
