
import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../chess/'); os.nice(3)
import numpy as np,chess,cz
name,out,ps_=sys.argv[1:4]; C=os.path.dirname(os.path.abspath(__file__))+'/../chess/'; D=pickle.load(open(C+ps_+'.pkl','rb')); net=cz.Net(C+name+'.pb.gz'); ch=[]; V=[]; MV=[]
for i,q in enumerate(D):
    b=chess.Board(q[1]); mv=list(b.legal_moves); MV.append([m.uci() for m in mv]); V.append(np.full(len(mv),np.nan))
    for k,m in enumerate(mv):
        d=b.copy(stack=False); d.push(m)
        if d.is_checkmate(): V[i][k]=1
        elif d.is_stalemate() or d.is_insufficient_material(): V[i][k]=0
        else: ch.append((i,k,[cz.raw(d),cz.raw(b)],d.turn,d.halfmove_clock))
for s in range(0,len(ch),256):
    p,v=net(cz.encode([(h,t,c) for _,_,h,t,c in ch[s:s+256]]))
    for (i,k,_,_,_),z in zip(ch[s:s+256],v): V[i][k]=-float(z)
pickle.dump([MV[i][int(np.argmax(V[i]))] for i in range(len(D))],open(out,'wb'))
