
import sys,os,pickle,zlib; C=sys.argv[1]; sys.path.insert(0,C); os.nice(3)
import numpy as np,chess,cz
name,posf,n,out=sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5]
rg=np.random.default_rng(zlib.crc32(name.encode())); old=cz.softm
def sm(l,t):                      # temperature 1.0 = the network's own probabilities (kept for the record); anything else = equal probabilities with random order
    if t==1.0: return old(l,t)
    p=1+1e-3*rg.random(len(l)); return p/p.sum()
cz.softm=sm
D=pickle.load(open(posf,'rb'))[:n]; B=[chess.Board(q[1]) for q in D]; net=cz.Net(C+name+'.pb.gz')
R=cz.run(net,B,100,{100},temp=2.0); pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
