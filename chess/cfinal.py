
import sys,os,pickle,warnings; warnings.filterwarnings('ignore'); H=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,H); sys.path.insert(0,H+'../two_games/'); import numpy as np,pandas as pd,cana,acg
CN=[f'maia-{r}' for r in range(1100,2000,100)]+['lc0-591226','lc0-703810','lc0-744204','lc0-752187']
def grid(s,level='own',names=CN):                 # arrays [judge, agent, position]
    pos=pickle.load(open(H+s+'.pkl','rb')); D={n:pickle.load(open(H+f'main/{n}_{s}_{level}.pkl','rb')) for n in names}; G={k:np.zeros((len(names),len(names),len(pos))) for k in ('conf','ok','s','g','h','r','jok','nopt')}
    for a,j in enumerate(names):
        for b,i in enumerate(names):
            if level!='own' and i!=j: continue
            q=cana.grade(pos,D[i],D[j])
            for k in G: G[k][a,b]=q[k]
    return pos,G
def boot(f,n,B=2000,seed=5): r=np.random.default_rng(seed); v=[f(r.integers(0,n,n)) for _ in range(B)]; return f(np.arange(n)),*np.percentile(v,[2.5,97.5])

def main():
    R={}; f=lambda t,s=100:f'{s*t[0]:+.1f} [{s*t[1]:+.1f}, {s*t[2]:+.1f}]'; N=len(CN); off=~np.eye(N,dtype=bool)
    for s in ('crit','gen','gold'):
        pos,G=grid(s); n=len(pos); ok=G['ok'][0]; S=G['s']; mu=G['nopt'][0,0]>1; di=np.arange(N); acc=ok.mean(1); own=S[di,di]; out=np.array([S[off[:,i],i].mean(0) for i in range(N)])     # agent x position
        tab=pd.DataFrame(dict(net=CN,acc=acc,conf=G['conf'][0].mean(1),judge_acc=G['jok'][:,0].mean(1),own=own.mean(1),outside=out.mean(1))); tab['own_signed']=tab.own-tab.acc; tab['out_signed']=tab.outside-tab.acc
        m=ok.astype(bool)&mu; tab['tie_own']=[own[i][m[i]].mean() for i in range(N)]; tab['tie_out']=[out[i][m[i]].mean() for i in range(N)]; w=~ok.astype(bool); tab['wrong_n']=w.sum(1); tab['wrong_own']=[own[i][w[i]].mean() for i in range(N)]; tab['wrong_out']=[out[i][w[i]].mean() for i in range(N)]
        print('=====',s,n,'positions, several right moves',round(mu.mean(),3)); print((tab.set_index('net')*[100]*9+0).round(1).to_string() if False else tab.round(3).to_string())
        def d1(ix): mm=m[:,ix]; return np.mean([(own[i][ix][mm[i]].mean()-out[i][ix][mm[i]].mean()) for i in range(N)])
        print('D1',s,f(boot(d1,n)),'all nets',bool((tab.tie_own>tab.tie_out).all()))
        print('D2',s,f(boot(lambda ix:(out[:,ix].mean(1)-ok[:,ix].mean(1)).mean(),n)),'all negative',bool((tab.out_signed<0).all()),'| own signed',f(boot(lambda ix:(own[:,ix].mean(1)-ok[:,ix].mean(1)).mean(),n)))
        pr=lambda x,y,t:np.mean([np.sign(x[i]-x[j])==np.sign(y[i]-y[j]) for i in range(N) for j in range(i) if abs(y[i]-y[j])>t])
        jr=np.mean([pr(np.delete(S[j].mean(1),j),np.delete(acc,j),0) if False else np.mean([np.sign(S[j,a].mean()-S[j,b].mean())==np.sign(acc[a]-acc[b]) for a in range(N) for b in range(a) if a!=j and b!=j and acc[a]!=acc[b]]) for j in range(N)])
        lm=np.array([c[:3] for c in CN]); cr=[(a,b) for a in range(N) for b in range(N) if lm[a]=='lc0' and lm[b]=='mai']
        print('pairs ranked right: own',round(pr(own.mean(1),acc,0),3),'outside average',round(pr(out.mean(1),acc,0),3),'single outside judge',round(jr,3),'| Leela against Maia pairs: true Leela ahead',np.mean([acc[a]>acc[b] for a,b in cr]),'own',np.mean([own[a].mean()>own[b].mean() for a,b in cr]),'outside',round(np.mean([np.mean([S[j,a].mean()>S[j,b].mean() for j in range(N) if j not in(a,b)]) for a,b in cr]),3))
        fam=np.array([[np.mean([S[j,i].mean() for j in range(N) if j!=i and lm[j]==k]) for k in('mai','lc0')] for i in range(N)]); print('score from Maia judges, from Leela judges: Maia agents',fam[lm=='mai'].mean(0).round(3),'Leela agents',fam[lm=='lc0'].mean(0).round(3))
        R[s]=(tab,G); sys.stdout.flush()
    # D4: correct every judge with three-piece answers, estimate accuracy on four-piece positions
    G,L=R['crit'][1],R['gold'][1]; n=G['ok'].shape[2]; k=L['ok'].shape[2]; F=lambda q:np.stack([q[u] for u in ('s','g','h','r')],-1); FG,FL=F(G),F(L)
    def est(ix,jx):
        o=np.zeros((N,N)); 
        for j in range(N):
            for a in range(N):
                y=L['ok'][j,a][jx]
                o[j,a]=y.mean() if y.min()==y.max() else acg.logit(FL[j,a][jx],y,1e-2)(FG[j,a][ix]).mean()
        return o
    r=np.random.default_rng(5); B=int(sys.argv[1]); I=(np.arange(n),np.arange(k)); vals=[]
    for b in range(B+1):
        ix,jx=I if b==0 else (r.integers(0,n,n),r.integers(0,k,k)); acc=G['ok'][0][:,ix].mean(1); raw=G['s'][:,:,ix].mean(2); e=est(ix,jx); au=np.abs(raw-acc); ae=np.abs(e-acc); di=np.arange(N)
        vals.append([au[off].mean(),ae[off].mean(),ae[off].mean()-au[off].mean(),au[di,di].mean(),ae[di,di].mean(),ae[di,di].mean()-au[di,di].mean(),(e-acc)[off].mean()])
        if b==0: E0=e; A0=acc
    v=np.array(vals)
    for i,t in enumerate(('outside raw abs error','outside corrected abs error','D4 change','own raw abs error','own corrected abs error','own change','outside corrected signed')): print(t,f((v[0,i],*np.percentile(v[1:,i],[2.5,97.5]))))
    print('per net change, outside',np.round([np.abs(E0-A0)[off[:,a],a].mean()-np.abs(G['s'].mean(2)-A0)[off[:,a],a].mean() for a in range(N)],3)); pickle.dump({s:R[s][0] for s in R},open(H+'tables.pkl','wb'))
if __name__=='__main__': main()
