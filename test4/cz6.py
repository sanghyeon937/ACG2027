
# Chess, 2,000 positions: 500 visits with equal probabilities (0.1% random differences) or, for the second 1,000 positions, with the network's own probabilities
import sys,os,pickle,time,zlib; C,T6,name,kind=sys.argv[1:5]; sys.path.insert(0,C); os.nice(3)
import numpy as np,chess,cz
if kind=='flat':
    rg=np.random.default_rng(zlib.crc32((name+'-500').encode())); old=cz.softm
    def sm(l,t):
        if t==1.0: return old(l,t)
        p=1+1e-3*rg.random(len(l)); return p/p.sum()
    cz.softm=sm
D=pickle.load(open(C+'ord.pkl','rb'))[:2000]; D=D if kind=='flat' else D[1000:]
t=time.time(); R=cz.run(cz.Net(C+name+'.pb.gz'),[chess.Board(q[1]) for q in D],500,{100,500},temp=2.0 if kind=='flat' else 1.0)
out=T6+f'{kind}500_{name}.pkl'; pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out); open(T6+'log','a').write(f'{kind} {name} {time.time()-t:.0f}s\n')
