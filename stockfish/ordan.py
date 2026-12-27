
# New 2,000 ordinary positions: network judges by family (criteria R0-R3)
import sys,os,pickle,numpy as np
H=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,H); sys.path.insert(0,H+'../chess/'); sys.path.insert(0,H+'../two_games/'); import sfan,cana
CN,mai,lc,N=sfan.CN,sfan.mai,sfan.lc,13
def main(s='ord'):
    C=H+'../chess/'; pos=pickle.load(open(C+s+'.pkl','rb')); D=[pickle.load(open(C+f'main/{c}_{s}_own.pkl','rb')) for c in CN]; n=len(pos); S=np.zeros((N,N,n)); ok=np.zeros((N,n)); jr=np.zeros(N); hi=np.zeros((N,n)); m=np.zeros(n)
    for j in range(N):
        for a in range(N):
            q=cana.grade(pos,D[a],D[j]); S[j,a]=q['s']; ok[a]=q['ok']; m=q['nopt']
        jr[j]=q['jok'].mean()
    T=[[x['mv'][int(np.argmax(x['P']))] for x in d['R']] for d in D]; assert T==sfan.tops(s,pos),'top moves differ'
    def fam(js): 
        def f(ix): return np.mean([S[j,a][ix].mean() for a in lc for j in js if j!=a])-np.mean([S[j,a][ix].mean() for a in mai for j in js if j!=a])
        return f
    M,L=fam(mai),fam(lc); B=lambda f:sfan.f1(sfan.boot(f,n))
    print(s,n,'judges right %',(100*jr).round(1).tolist()); print('R0 truth',B(lambda ix:sfan.lm(ok,ix))); print('R1 Maia judges',B(M)); print('R2 Leela judges',B(L)); print('R3 half and half',B(lambda ix:.5*M(ix)+.5*L(ix)))
    print('all outside judges, plain mean',B(fam(np.arange(N))))
    di=np.arange(N); O=S[di,di]; print('self',B(lambda ix:sfan.lm(O,ix)))
    for j in range(N): print('  ',CN[j],'Leela>Maia pairs',np.mean([S[j,a].mean()>S[j,b].mean() for a in lc if a!=j for b in mai if b!=j]).round(2),'diff',round(100*(np.mean([S[j,a].mean() for a in lc if a!=j])-np.mean([S[j,b].mean() for b in mai if b!=j])),1))
    out=np.array([S[[j for j in range(N) if j!=a],a].mean() for a in range(N)]); print('outside score - truth',(100*(out-ok.mean(1))).round(1).tolist(),'self - truth',(100*(O.mean(1)-ok.mean(1))).round(1).tolist())
    mu=m>1; t=[(O[a][mu&(ok[a]>0)].mean()-np.mean([S[j,a][mu&(ok[a]>0)].mean() for j in range(N) if j!=a])) for a in range(N)]; print('several right moves: self - outside',(100*np.array(t)).round(1).tolist())
    pickle.dump((S,ok,jr,m),open(H+f'grid_{s}.pkl','wb'))
if __name__=='__main__': main(*sys.argv[1:])
