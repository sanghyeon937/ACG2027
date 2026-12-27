
import sys,os,pickle,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); os.nice(5)
import numpy as np,chess,cz
net,posf,out,sims,level=sys.argv[1:6]; marks=[int(x) for x in sims.split(',')]
D=pickle.load(open(posf,'rb')); B=[chess.Board(f) for _,f,_ in D]; n=cz.Net(net); temp=1.0
if level!='own':                                 # temperature that gives the wanted mean top probability
    L=[]
    for s in range(0,len(B),256):
        bs=B[s:s+256]; p,_=n(cz.encode([([cz.raw(b)],b.turn,b.halfmove_clock) for b in bs])); L+=[p[i][[cz.midx(m,b.turn) for m in b.legal_moves]] for i,b in enumerate(bs)]
    lo,hi=np.log(.02),np.log(60)
    for _ in range(40):
        t=(lo+hi)/2; m=np.mean([cz.softm(l.astype(float),np.exp(t)).max() for l in L])
        if m>float(level): lo=t
        else: hi=t
    temp=float(np.exp((lo+hi)/2))
t=time.time(); R=cz.run(n,B,max(marks),set(marks),temp=temp); pickle.dump(dict(temp=temp,sec=time.time()-t,R=R),open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
