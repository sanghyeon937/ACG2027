
import pickle,numpy as np,pandas as pd,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../acg/'); import acg
def loadp(f): return pickle.load(open(f,'rb'))
def grade(pos,ag,jd,m=0):                      # one network's top move graded by one judge's search
    n=len(pos); o={k:np.zeros(n) for k in ('conf','ok','s','g','h','r','jok','nopt')}
    for i,(c,f,v) in enumerate(pos):
        a,j=ag['R'][i],jd['R'][i]; x=int(np.argmax(a['P'])); N,Q=j['marks'][m]; t=int(np.argmax(N)); mv=a['mv']; best=max(v.values()); T=N.sum()
        o['conf'][i]=a['P'][x]; o['ok'][i]=v[mv[x]]==best; o['s'][i]=t==x; o['g'][i]=min(Q[N>0].max()-Q[x],2) if N[x]>0 else 2; o['h'][i]=N[x]/T; o['r'][i]=(N*np.where(N>0,Q,0)).sum()/T; o['jok'][i]=v[mv[t]]==best; o['nopt'][i]=sum(z==best for z in v.values())
    o['ok']=o['ok']>0; o['s']=o['s']>0; return o
def cross(pos,D,m=0):
    R=[]
    for j in D:
        for a in D:
            d=grade(pos,D[a],D[j],m); ok,s,mu=d['ok'],d['s'],d['nopt']>1
            R.append(dict(judge=j,agent=a,rel='self' if a==j else 'outside',fam='same' if a[:3]==j[:3] else 'other',acc=ok.mean(),conf=d['conf'].mean(),agree=s.mean(),jacc=d['jok'].mean(),U=(~ok&s).mean(),D=(ok&~s).mean(),tie=s[ok&mu].mean(),uniq=s[ok&~mu].mean(),wrongsame=s[~ok].mean()))
    R=pd.DataFrame(R); R['signed']=R.agree-R.acc; return R
