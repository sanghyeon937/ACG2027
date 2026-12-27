
# Experiments 1 and 2: own search (100 visits, first 6,000 positions) with other search settings
import sys,os,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
A,T7,R0=sys.argv[1:4]; sys.path.insert(0,A); import acg
NP=6000; NI=dict(c4=84,ot=72); SETS=dict(base={},fpu={'FPU':'1'},win={'WINCHK':'1'},c075={'CPUCT':'0.75'},c3={'CPUCT':'3'}); ix=np.arange(NP)
def tnet(g,w,k,i):
    if w: return R0+f'{g}{w}_{k}_{i}.net'                     # the program for 256 units reads .net as it is
    H=256 if w else 128; f=R0+f'{g}{w}_{k}_{i}.tnet'
    if os.path.exists(f): return f
    f=T7+f'{g}{w}_{k}_{i}.tnet'; x=np.fromfile(R0+f'{g}{w}_{k}_{i}.net','<f4'); p=NI[g]*H+H; y=x.copy(); y[p:p+H*H]=x[p:p+H*H].reshape(H,H).T.ravel(); y.tofile(f); return f
def job(x):
    s,g,w,k,i=x; AC=acg.A_[g]; f=T7+f'o_{s}_{g}{w}_{k}_{i}.bin'; subprocess.run(['nice','-n','3',T7+f'{g}_s{256 if w else 128}','dump',tnet(g,w,k,i),T7+g+'_T6.set',f,str(NP),'100'],check=True,env=dict(os.environ,**SETS[s]))
    z=np.fromfile(f,'<f4').reshape(NP,3*AC); os.remove(f); m=z[:,:AC].argmax(1); N=z[:,AC:2*AC]; t=N==N.max(1,keepdims=True); S=acg.rset(T7+g+'_T6.set',g); return x,(t[ix,m]/t.sum(1)).mean(),(S['v'][ix,m]==S['best']).mean()
J=[(s,g,w,k,i) for s in SETS for g in ('c4','ot') for w,K in (('',8),('w',6)) for k in 'zp' for i in range(1,K+1) if not (s=='win' and g=='ot')]
with ThreadPoolExecutor(4) as e: R=list(e.map(job,J))
import pickle; pickle.dump(R,open(T7+'own12.pkl','wb')); print(len(R))
