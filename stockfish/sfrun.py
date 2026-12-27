
import sys,os,pickle,math,chess,chess.engine; os.nice(3)
posf,out,k,K,SF=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; D=pickle.load(open(posf,'rb'))
e=chess.engine.SimpleEngine.popen_uci(SF); e.configure({'Threads':1,'Hash':128}); L=chess.engine.Limit; R={}
def sc(p,turn): s=p.pov(turn); return (s.score(),s.mate())          # centipawns or mate distance for the side given
for i in range(k,len(D),K):
    b=chess.Board(D[i][1]); r=e.analyse(b,L(depth=20),game=object()); q=dict(A=r['pv'][0].uci(),Asc=sc(r['score'],b.turn),Adepth=r['depth'],Anodes=r['nodes'],B={})
    for m in b.legal_moves:
        d=b.copy(stack=False); d.push(m)
        if d.is_checkmate(): q['B'][m.uci()]=(None,1)
        elif d.is_stalemate() or d.is_insufficient_material(): q['B'][m.uci()]=(0,None)
        else: x=e.analyse(d,L(nodes=200000),game=object()); q['B'][m.uci()]=sc(x['score'],b.turn)
    R[i]=q
e.quit(); pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
