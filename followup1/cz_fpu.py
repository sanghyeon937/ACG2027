
# Leela-format convolutional networks (Maia, Leela releases) in PyTorch, and the same PUCT search as in the two small games
import gzip,struct,sys,os,math,time,numpy as np,torch,chess
torch.set_num_threads(1); torch.set_grad_enabled(False)
def msg(b):
    p=0; o={}
    def vi():
        nonlocal p
        x=s=0
        while True:
            c=b[p]; p+=1; x|=(c&127)<<s; s+=7
            if c<128: return x
    while p<len(b):
        t=vi(); f,w=t>>3,t&7
        if w==0: v=vi()
        elif w==1: v=b[p:p+8]; p+=8
        elif w==2: n=vi(); v=b[p:p+n]; p+=n
        elif w==5: v=struct.unpack('<f',b[p:p+4])[0]; p+=4
        else: raise ValueError(w)
        o.setdefault(f,[]).append(v)
    return o
def layer(b): m=msg(b); a=m[1][0]; z=m[2][0]; assert m.get(4,[1])[0] in(0,1); return a+(z-a)*np.frombuffer(m[3][0],'<u2').astype(np.float32)/65535
class Net:
    def __init__(s,path):
        m=msg(gzip.open(path).read()); fm=msg(m[4][0]); nf=msg(fm[2][0]) if 2 in fm else {}; s.fmt={k:v[0] for k,v in nf.items()}; w=msg(m[10][0]); T=torch.from_numpy
        def conv(b,k):
            c=msg(b); W=layer(c[1][0]); mean=layer(c[3][0]) if 3 in c else None; bias=layer(c[2][0]) if 2 in c else None
            if mean is None: n=len(bias); return T(W.reshape(n,-1,k,k).copy()),T(bias.copy())
            n=len(mean); var=layer(c[4][0]); ga=layer(c[5][0]) if 5 in c else np.ones(n,np.float32); be=layer(c[6][0]) if 6 in c else np.zeros(n,np.float32); q=ga/np.sqrt(var+1e-5); W=W.reshape(n,-1,k,k)*q[:,None,None,None]; b0=(bias if bias is not None else 0)
            return T(W.astype(np.float32)),T((be+(b0-mean)*q).astype(np.float32))
        s.inp=conv(w[1][0],3); s.C=len(s.inp[1]); s.res=[]
        for r in w.get(2,[]):
            r=msg(r); e=None
            if 3 in r: q=msg(r[3][0]); b1=layer(q[2][0]); b2=layer(q[4][0]); e=(T(layer(q[1][0]).reshape(len(b1),-1)),T(b1),T(layer(q[3][0]).reshape(len(b2),-1)),T(b2))
            s.res.append((conv(r[1][0],3),conv(r[2][0],3),e))
        s.p1=conv(w[11][0],3) if 11 in w else None
        s.pol=conv(w[3][0],3 if s.p1 else 1); s.pfc=None
        if not s.p1: b=layer(w[5][0]); s.pfc=(T(layer(w[4][0]).reshape(len(b),-1)),T(b))
        s.val=conv(w[6][0],1); b=layer(w[8][0]); s.v1=(T(layer(w[7][0]).reshape(len(b),-1)),T(b)); b=layer(w[10][0]); s.v2=(T(layer(w[9][0]).reshape(len(b),-1)),T(b)); s.wdl=len(b)==3
        assert s.fmt.get(7,0) in (0,1),('activation',s.fmt)
    def __call__(s,x):
        F=torch.nn.functional; x=torch.from_numpy(x); x=F.relu(F.conv2d(x,*s.inp,padding=1))
        for a,b,e in s.res:
            y=F.relu(F.conv2d(x,*a,padding=1)); y=F.conv2d(y,*b,padding=1)
            if e is not None: z=F.linear(F.relu(F.linear(y.mean((2,3)),e[0],e[1])),e[2],e[3]); y=torch.sigmoid(z[:,:s.C,None,None])*y+z[:,s.C:,None,None]
            x=F.relu(x+y)
        if s.p1: p=F.conv2d(F.relu(F.conv2d(x,*s.p1,padding=1)),*s.pol,padding=1).flatten(1)[:,PMAP]
        else: p=F.linear(F.relu(F.conv2d(x,*s.pol)).flatten(1),*s.pfc)
        v=F.linear(F.relu(F.linear(F.relu(F.conv2d(x,*s.val)).flatten(1),*s.v1)),*s.v2)
        if s.wdl: v=torch.softmax(v,1); v=v[:,0]-v[:,2]
        else: v=torch.tanh(v)[:,0]
        return p.numpy(),v.numpy()
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
def _maps():
    ns={}; exec(open(HERE+'lc_policy_index.py').read(),ns); pi=ns['policy_index']; src=open(HERE+'lc_lc0_az_policy_map.py').read().replace('from policy_index import policy_index',''); n2={'policy_index':pi,'__name__':'m'}; exec(src,n2); ix=n2['make_map']('index'); inv=np.full(len(pi),-1); 
    for e,i in enumerate(ix):
        if i>=0: inv[i]=e
    assert (inv>=0).all(); return {m:i for i,m in enumerate(pi)},torch.from_numpy(inv)
PIX,PMAP=_maps()
def raw(b): c=b.occupied_co; return np.array([getattr(b,t)&c[k] for k in (True,False) for t in ('pawns','knights','bishops','rooks','queens','kings')],dtype=np.uint64)
def encode(items):                                  # items: (list of the last boards as raw arrays, newest first; side to move; half-move clock)
    B=len(items); H=np.zeros((B,8,12),np.uint64); blk=np.zeros(B,bool); r50=np.zeros(B,np.float32)
    for i,(h,turn,c) in enumerate(items):
        n=len(h)
        for t in range(8): H[i,t]=h[t] if t<n else h[-1]
        blk[i]=not turn; r50[i]=c
    if blk.any(): q=H[blk].byteswap(); H[blk]=np.concatenate([q[:,:,6:],q[:,:,:6]],2)
    P=np.unpackbits(H.view(np.uint8).reshape(B,8,12,8),axis=-1,bitorder='little').reshape(B,8,12,8,8).astype(np.float32); X=np.zeros((B,112,8,8),np.float32)
    for t in range(8): X[:,13*t:13*t+12]=P[:,t]
    X[:,108]=blk[:,None,None]; X[:,109]=r50[:,None,None]; X[:,111]=1; return X
def midx(m,turn): 
    a,b=(m.from_square,m.to_square) if turn else (m.from_square^56,m.to_square^56); u=chess.SQUARE_NAMES[a]+chess.SQUARE_NAMES[b]
    if m.promotion and m.promotion!=chess.KNIGHT: u+=chess.piece_symbol(m.promotion)
    return PIX[u]
class Node:
    __slots__=('mv','P','N','W','ch','ix','term')
def softm(l,t): l=l/t; l=np.exp(l-l.max()); return l/l.sum()
def new(board):                                      # legal moves and whether the game is over here
    n=Node(); n.mv=list(board.legal_moves); n.term=None
    if not n.mv: n.term=-1.0 if board.is_check() else 0.0
    elif board.is_insufficient_material(): n.term=0.0
    n.ch=[None]*len(n.mv); n.N=np.zeros(len(n.mv),np.float32); n.W=np.zeros(len(n.mv),np.float32); return n
def run(net,boards,sims,marks,temp=1.0,cp=1.5,batch=256,flat=False):   # visits and mean values of every root move at each mark
    out=[]
    for s0 in range(0,len(boards),batch):
        bs=boards[s0:s0+batch]; roots=[new(b) for b in bs]; r0=[raw(b) for b in bs]; p,v=net(encode([([r],b.turn,b.halfmove_clock) for r,b in zip(r0,bs)])); res=[dict(P=softm(p[i][[midx(m,b.turn) for m in r.mv]],1.0),v=float(v[i]),marks=[]) for i,(r,b) in enumerate(zip(roots,bs))]
        for i,(r,b) in enumerate(zip(roots,bs)): r.P=softm(p[i][[midx(m,b.turn) for m in r.mv]],temp)
        for t in range(1,sims+1):
            leaf=[]; todo=[]
            for i,(r,b0) in enumerate(zip(roots,bs)):
                b=b0.copy(stack=False); path=[]; x=r; hist=[r0[i]]; keys={b._transposition_key()}; val=None
                while True:
                    k=int(np.argmax(np.divide(x.W,x.N,out=np.full_like(x.W,(x.W.sum()/x.N.sum()-0.33*math.sqrt(x.P[x.N>0].sum())) if x.N.sum()>0 else 0.0),where=x.N>0)+cp*x.P*math.sqrt(1+x.N.sum())/(1+x.N))); path.append((x,k)); b.push(x.mv[k]); hist.append(raw(b)); kk=b._transposition_key()
                    if kk in keys: val=0.0; break                     # a repeated position counts as a draw
                    keys.add(kk); c=x.ch[k]
                    if c is None: c=new(b); x.ch[k]=c; 
                    elif c.term is None: x=c; continue
                    if c.term is not None: val=c.term; break
                    leaf.append(([h for h in hist[:-9:-1]],b.turn,b.halfmove_clock)); todo.append((path,c,b.turn)); break
                if val is not None: back(path,val)
            if leaf:
                p,v=net(encode(leaf))
                for j,(path,c,turn) in enumerate(todo): c.P=softm(p[j][[midx(m,turn) for m in c.mv]],temp); back(path,float(v[j]))
            if t in marks:
                for i,r in enumerate(roots): res[i]['marks'].append((r.N.copy(),np.divide(r.W,r.N,out=np.full_like(r.W,-9),where=r.N>0)))
        for i,r in enumerate(roots): res[i]['mv']=[m.uci() for m in r.mv]
        out+=res
    return out
def back(path,val):                                  # val: value for the side to move after the last move of the path
    for x,k in reversed(path): val=-val; x.N[k]+=1; x.W[k]+=val
