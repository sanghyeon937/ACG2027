# The search of cz.run (same rule, same networks, same numbers), with the walk down the tree in C: long searches of drawn endgames go more than a hundred moves deep, which python-chess repeats for every visit
import ctypes,os,numpy as np,chess,cz
lib=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libczfast.so')); lib.back.argtypes=[ctypes.c_int,ctypes.c_double]; lib.descend.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_float]+[ctypes.c_void_p]*3; lib.bind.argtypes=[ctypes.c_void_p]*15+[ctypes.c_int]; lib.hist.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
TAB=np.full((2,8*4096),-1,np.int32)                       # policy index of a coded move: from + 64 to + 4096 promotion
for tr in (0,1):
    for a in range(64):
        for b in range(64):
            for pr in (0,2,3,4,5):
                try: TAB[tr,a|b<<6|pr<<12]=cz.midx(chess.Move(a,b,pr or None),bool(tr))
                except KeyError: pass
def enc(H,blk,r50):                                       # cz.encode from ready history arrays
    B=len(H); H=H.copy()
    if blk.any(): q=H[blk].byteswap(); H[blk]=np.concatenate([q[:,:,6:],q[:,:,:6]],2)
    Q=np.unpackbits(H.view(np.uint8).reshape(B,8,12,8),axis=-1,bitorder='little').reshape(B,8,12,8,8).astype(np.float32); X=np.zeros((B,112,8,8),np.float32)
    for t in range(8): X[:,13*t:13*t+12]=Q[:,t]
    X[:,108]=blk[:,None,None]; X[:,109]=r50[:,None,None]; X[:,111]=1; return X
def run(net,boards,sims,marks,cp=1.5,batch=60,pmax=4096):
    out=[]; TM=chess.Board(None)
    for s0 in range(0,len(boards),batch):
        bs=boards[s0:s0+batch]; nb=len(bs); M=nb*(sims+1)+2; E=M*30; assert all(not b.castling_rights for b in bs)
        e0=np.zeros(M,np.int64); nm=np.zeros(M,np.int32); par=np.full(M,-1,np.int32); ch=np.empty(E,np.int32); term=np.zeros(M,np.float32); P=np.empty(E,np.float32); N=np.empty(E,np.float32); W=np.empty(E,np.float32); ist=np.zeros(M,np.int8); turn=np.zeros(M,np.int8); epk=np.full(M,-1,np.int8); raw=np.zeros((M,12),np.uint64); mv=np.empty(E,np.uint16); ep=np.full(M,-1,np.int8); clk=np.zeros(M,np.int32)
        pn=np.zeros(nb*pmax,np.int32); pk=np.zeros(nb*pmax,np.int32); pl=np.zeros(nb,np.int32); ptr=lambda a:a.ctypes.data; lib.bind(*[ptr(a) for a in (e0,nm,par,ch,term,P,N,W,ist,turn,epk,raw,pn,pk,pl)],pmax); nx=0; ne=0
        def put(b,p,r):                                   # stores position b (raw arrays r) in slot nx
            raw[nx]=r; turn[nx]=b.turn; epk[nx]=b.ep_square if b.ep_square is not None and b.has_legal_en_passant() else -1; ep[nx]=-1 if b.ep_square is None else b.ep_square; clk[nx]=b.halfmove_clock; par[nx]=p
        def grow(b):                                      # legal moves of slot nx, in the order of python-chess
            nonlocal nx,ne
            c=cz.new(b); n=len(c.mv); e0[nx]=ne; nm[nx]=n; assert ne+n<=E; mv[ne:ne+n]=[m.from_square|m.to_square<<6|(m.promotion or 0)<<12 for m in c.mv]; ch[ne:ne+n]=-1; N[ne:ne+n]=0; W[ne:ne+n]=0
            if c.term is not None: ist[nx]=1; term[nx]=c.term
            x=nx; nx+=1; ne+=n; return x,c
        def ev(xs):                                       # network on slots xs: probabilities stored, values returned
            xs=np.asarray(xs,np.int32); H=np.empty((len(xs),8,12),np.uint64); lib.hist(len(xs),ptr(xs),ptr(H)); p,v=net(enc(H,turn[xs]==0,clk[xs].astype(np.float32)))
            for j,x in enumerate(xs): a,n=e0[x],nm[x]; P[a:a+n]=cz.softm(p[j][TAB[int(turn[x])][mv[a:a+n]]],1.0)
            return v
        roots=[]; keep=[]
        for b in bs: put(b,-1,cz.raw(b)); x,c=grow(b); roots.append(x); keep.append(c)
        v=ev(roots); res=[dict(P=P[e0[x]:e0[x]+nm[x]].copy(),v=float(v[i]),marks=[]) for i,x in enumerate(roots)]; R=np.asarray(roots,np.int32); oi=np.zeros(nb,np.int32); op=np.zeros(nb,np.int32); ok=np.zeros(nb,np.int32); deep=0
        for t in range(1,sims+1):
            c_=lib.descend(nb,ptr(R),cp,ptr(oi),ptr(op),ptr(ok)); assert c_>=0,'path too long'; leaf=[]; who=[]
            for j in range(c_):
                i,p,k=int(oi[j]),int(op[j]),int(ok[j]); wp,wn,wb,wr,wq,wk,bp,bn,bb,br,bq,bk=raw[p].tolist(); b=TM.copy(stack=False); b.pawns=wp|bp; b.knights=wn|bn; b.bishops=wb|bb; b.rooks=wr|br; b.queens=wq|bq; b.kings=wk|bk; w=wp|wn|wb|wr|wq|wk; l=bp|bn|bb|br|bq|bk; b.occupied_co[True]=w; b.occupied_co[False]=l; b.occupied=w|l; b.turn=bool(turn[p]); b.ep_square=None if ep[p]<0 else int(ep[p]); b.halfmove_clock=int(clk[p])
                m=int(mv[e0[p]+k]); b.push(chess.Move(m&63,m>>6&63,(m>>12) or None)); put(b,p,cz.raw(b))
                if lib.isrep(p,nx): ch[e0[p]+k]=-2; par[nx]=-1; lib.back(i,0.0); continue
                x,c=grow(b); ch[e0[p]+k]=x
                if c.term is not None: lib.back(i,float(c.term)); continue
                leaf.append(x); who.append(i)
            if leaf:
                v=ev(leaf)
                for j,i in enumerate(who): lib.back(i,float(v[j]))
            if t in marks:
                for i,x in enumerate(roots): a,n=e0[x],nm[x]; q=N[a:a+n]; res[i]['marks'].append((q.copy(),np.divide(W[a:a+n],q,out=np.full(n,-9,np.float32),where=q>0)))
        for i,c in enumerate(keep): res[i]['mv']=[m.uci() for m in c.mv]
        out+=res
    return out
