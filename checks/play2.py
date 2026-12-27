
import sys,os,pickle,json; H=os.path.dirname(os.path.abspath(__file__))+'/'; C=H+'../chess/'; sys.path.insert(0,C); os.nice(3)
import numpy as np,chess,chess.engine,cz,pos,glob
name,mode,G,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
D=[q for q in pickle.load(open(C+'ord2.pkl','rb')) if max(q[2].values())==1][:G]; net=cz.Net(C+name+'.pb.gz'); T=pos.tb([os.path.dirname(f) for f in glob.glob(H+'../**/KQvK.rtbw',recursive=True)][0])
e=chess.engine.SimpleEngine.popen_uci(H+'../stockfish/stockfish'); e.configure({'Threads':1,'Hash':16}); B=[chess.Board(q[1]) for q in D]; me=[b.turn for b in B]; res=[None]*len(B); thrown=[False]*len(B); n=[0]*len(B); seen=[{b.epd()} for b in B]
def enc(bs): return [([cz.raw(b)],b.turn,b.halfmove_clock) for b in bs]
def ban(b,mv):
    k=[]
    for m in mv:
        d=b.copy(stack=False); d.push(m); k.append(d.epd() in SEEN[id(b)])
    return np.array(k) if not all(k) else np.zeros(len(mv),bool)
SEEN={id(b):q for b,q in zip(B,seen)}
def pick(bs):
    if mode=='policy':
        p,_=net(cz.encode(enc(bs))); r=[]
        for i,b in enumerate(bs): mv=list(b.legal_moves); r.append(mv[int(np.argmax(np.where(ban(b,mv),-1e9,p[i][[cz.midx(m,b.turn) for m in mv]])))])
        return r
    ch=[];V=[]
    for i,b in enumerate(bs):
        mv=list(b.legal_moves); V.append((mv,np.zeros(len(mv))))
        for k,m in enumerate(mv):
            d=b.copy(stack=False); d.push(m)
            if d.is_checkmate(): V[i][1][k]=1
            elif d.is_stalemate() or d.is_insufficient_material(): V[i][1][k]=0
            else: ch.append((i,k,([cz.raw(d),cz.raw(b)],d.turn,d.halfmove_clock)))
    for s in range(0,len(ch),256):
        _,v=net(cz.encode([c[2] for c in ch[s:s+256]]))
        for (i,k,_),z in zip(ch[s:s+256],v): V[i][1][k]=-float(z)
    return [mv[int(np.argmax(np.where(ban(b,mv),-1e9,v)))] for b,(mv,v) in zip(bs,V)]
for step in range(75):
    A=[i for i in range(len(B)) if res[i] is None]
    if not A: break
    for i,m in zip(A,pick([B[i] for i in A])):
        b=B[i]; b.push(m); n[i]+=1; seen[i].add(b.epd())
        if b.is_checkmate(): res[i]='win'; continue
        if b.is_stalemate() or b.is_insufficient_material(): res[i]='draw'; thrown[i]=True; continue
        if -pos.outcome(b,T)<1: thrown[i]=True
        if b.is_repetition(3): res[i]='repeat'; continue
        if b.halfmove_clock>=100: res[i]='fifty'; continue
        b.push(e.play(b,chess.engine.Limit(nodes=20000)).move)
        if b.is_checkmate(): res[i]='loss'
        elif b.is_stalemate() or b.is_insufficient_material(): res[i]='draw'
        elif b.is_repetition(3): res[i]='repeat'
        elif b.halfmove_clock>=100: res[i]='fifty'
e.quit(); pickle.dump((name,mode,res,thrown,n),open(out,'wb'))
