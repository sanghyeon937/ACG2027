
import chess,chess.syzygy,random,pickle,sys
TB=None
def tb(d):
    global TB
    if TB is None: TB=chess.syzygy.open_tablebase(d)
    return TB
def outcome(b,T):                                  # result for the side to move: 1, 0, -1
    if b.is_checkmate(): return -1
    if b.is_stalemate() or b.is_insufficient_material(): return 0
    w=T.probe_wdl(b); return (w>0)-(w<0)
def moves(b,T):
    o={}
    for m in b.legal_moves: b.push(m); o[m.uci()]=-outcome(b,T); b.pop()
    return o
C3=['KPvK','KQvK','KRvK']; C4=['KBBvK','KBNvK','KBPvK','KBvKB','KBvKN','KBvKP','KNNvK','KNPvK','KNvKN','KNvKP','KPPvK','KPvKP','KQBvK','KQNvK','KQPvK','KQQvK','KQRvK','KQvKB','KQvKN','KQvKP','KQvKQ','KQvKR','KRBvK','KRNvK','KRPvK','KRRvK','KRvKB','KRvKN','KRvKP','KRvKR']
def sample(cls,R):
    a,b=cls.split('v'); w=R.random()<.5; ps=[(x,w) for x in a]+[(x,not w) for x in b]; sq=R.sample(range(64),len(ps)); bd=chess.Board(None); 
    for (x,c),s in zip(ps,sq):
        if x=='P' and s//8 in (0,7): return None
        bd.set_piece_at(s,chess.Piece(chess.PIECE_SYMBOLS.index(x.lower()),c))
    bd.turn=R.random()<.5
    return bd if bd.is_valid() else None
def make(classes,per,seed,T,tries=60000,most=1.0,ban=()):          # positions where the choice of move changes the result
    R=random.Random(seed); out=[]
    for c in classes:
        k=0; seen=set()
        for _ in range(tries):
            if k>=per: break
            b=sample(c,R)
            if b is None: continue
            f=b.fen()
            if f in seen: continue
            seen.add(f); o=moves(b,T)
            if len(o)>1 and len(set(o.values()))>1 and sum(z==max(o.values()) for z in o.values())<=most*len(o) and f not in ban: out.append((c,f,o)); k+=1
    R.shuffle(out); return out
