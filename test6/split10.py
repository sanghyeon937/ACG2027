
# (own search of all 13 networks on the new positions added) Chess: every grading split into drawn and won positions, straight from the stored search records (dictionaries keyed by move, no earlier function used)
import pickle,glob,sys,csv,math,random
import numpy as np
W=sys.argv[1]; C=W+'/.cache/chess/'; SF=W+'/.cache/sf/'; A=W+'/.cache/acg/'
MA=[f'maia-{k}' for k in range(1100,2000,100)]; LE=['lc0-591226','lc0-703810','lc0-744204','lc0-752187']; NET=MA+LE; J4=['maia-1100','maia-1300','maia-1500','maia-1900']
L=lambda p:pickle.load(open(p,'rb'))
def rec(p): r=L(p); return r['R'] if isinstance(r,dict) else r
def share(r,k):                                   # share of credit for each move: most visited, ties split
    N=[float(x) for x in r['marks'][k][0]]; m=max(N); t=[x==m for x in N]; return {u:(1/sum(t) if y else 0.) for u,y in zip(r['mv'],t)}
def accept(r,k,w):                                # visited and mean value at most w below the most visited move(s)
    N,Q=r['marks'][k]; m=max(N); lead=[q for n,q in zip(N,Q) if n==m]; return {u:(sum((n>0 and q0-q<=w) for q0 in lead)/len(lead)) for u,n,q in zip(r['mv'],N,Q)}
def sepval(p):                                    # separate searches: value of each move, in the order of the legal moves of the "own" record
    return L(p)
def win(x): c,m=x; return (100. if m>0 else 0.) if m is not None else 100/(1+math.exp(-0.00368208*c))
def sets():
    D=L(C+'ord.pkl'); own={x:rec(C+f'main/{x}_ord_own.pkl') for x in NET}; top=L(SF+'top_ord.pkl'); sf={}
    for f in glob.glob(SF+'out/ord_?.pkl'): sf.update(L(f))
    yield 'first 2,000 (seed 2027)',D,{x:top[i] for i,x in enumerate(NET)},own,{j:L(A+f't6/flat500_{j}.pkl') for j in J4},{j:L(A+f't5/sep_{j}.pkl') for j in J4},sf
    D=L(C+'ord2.pkl'); top=L(SF+'top_ord2.pkl'); sf={}
    for f in glob.glob(SF+'out/ord2_?.pkl'): sf.update(L(f))
    yield 'second 2,000 (seed 2028)',D,{x:top[i] for i,x in enumerate(NET)},None,None,None,sf
    D=L(C+'ord3.pkl'); T={x:[r['mv'][max(range(len(r['mv'])),key=lambda i:r['P'][i])] for r in L(A+f't8/top_{x}.pkl')] for x in NET}
    yield 'new 2,000 (seed 2029)',D,T,{x:rec(A+(f't8/own_{x}.pkl' if x in J4 else f't10/own_{x}.pkl')) for x in NET},{j:L(A+f't8/flat_{j}.pkl') for j in J4},{j:L(A+f't8/sep_{j}.pkl') for j in J4},None
def table(name,D,T,own,flat,sep,sf):
    n=len(D); best=[max(d[2].values()) for d in D]; nr=[sum(v==max(d[2].values()) for v in d[2].values()) for d in D]; G={}
    G['exact']={x:[float(D[i][2][T[x][i]]==best[i]) for i in range(n)] for x in NET}
    def judges(js,f):                             # average over judges, a judge never grades itself
        S={j:[f(j,i) for i in range(n)] for j in js}; return {x:[sum(S[j][i][T[x][i]] for j in js if j!=x)/sum(j!=x for j in js) for i in range(n)] for x in NET}
    if own and len(own)==13:
        G['own search']={x:[share(own[x][i],0)[T[x][i]] for i in range(n)] for x in NET}
        G['nine Maia, same move, 100']=judges(MA,lambda j,i:share(own[j][i],0)); G['four Leela, same move, 100']=judges(LE,lambda j,i:share(own[j][i],0))
    if own: G['four Maia, same move, 100']=judges(J4,lambda j,i:share(own[j][i],0))
    if flat: G['four Maia, no preference, 500']=judges(J4,lambda j,i:share(flat[j][i],-1)); G['four Maia, no preference + tolerance, 500']=judges(J4,lambda j,i:accept(flat[j][i],-1,.1))
    if sep:
        mv=[own[J4[0]][i]['mv'] for i in range(n)]; V={j:[dict(zip(mv[i],[float(z) for z in sep[j][i]])) for i in range(n)] for j in J4}
        G['four Maia, separate search']=judges(J4,lambda j,i:{u:float(v>=max(V[j][i].values())-.1) for u,v in V[j][i].items()}); G['four Maia, mean loss']=judges(J4,lambda j,i:{u:v-max(V[j][i].values()) for u,v in V[j][i].items()})
    if sf:
        P=[{u:win(x) for u,x in sf[i]['B'].items()} for i in range(n)]; G['Stockfish best move']={x:[float(T[x][i]==sf[i]['A']) for i in range(n)] for x in NET}; G['Stockfish win probability']={x:[float(max(P[i].values())-P[i][T[x][i]]<=10) for i in range(n)] for x in NET}
    out=[]
    for part,ix in (('all',range(n)),('drawn',[i for i in range(n) if best[i]==0]),('won',[i for i in range(n) if best[i]==1]),('drawn, 9 or more right',[i for i in range(n) if best[i]==0 and nr[i]>=9]),('won, 9 or more right',[i for i in range(n) if best[i]==1 and nr[i]>=9]),('drawn, fewer than 9',[i for i in range(n) if best[i]==0 and nr[i]<9]),('won, fewer than 9',[i for i in range(n) if best[i]==1 and nr[i]<9])):
        ix=list(ix); tr={x:sum(G['exact'][x][i] for i in ix) for x in NET}
        for g,S in G.items():
            d=[sum(S[x][i] for x in LE)/4-sum(S[x][i] for x in MA)/9 for i in ix]; m=len(d); da=np.array(d); rg=np.random.default_rng(7); b=np.sort(np.concatenate([da[rg.integers(0,m,(500,m))].mean(1) for _ in range(40)])); s={x:sum(S[x][i] for i in ix) for x in NET}
            un=[(l,q) for l in LE for q in MA if abs(tr[l]-tr[q])>1e-9]; ok=sum((s[l]-s[q])*(tr[l]-tr[q])>1e-9 for l,q in un); out.append([name,part,m,g,round(100*sum(d)/m,3),round(100*b[500],2),round(100*b[19499],2),ok,len(un)])
    return out
rows=[r for s in sets() for r in table(*s)]
w=csv.writer(open(W+'/chess_drawn_won.csv','w')); w.writerow(['positions','part','n','grading','Leela minus Maia (points; value units x100 for mean loss)','low','high','pairs right','pairs']); w.writerows(rows)
for r in rows: print(f'{r[0][:22]:22s} {r[1]:5s} n={r[2]:4d} {r[3]:42s} {r[4]:6.1f} [{r[5]:.1f}, {r[6]:.1f}]  {r[7]}/{r[8]}')
