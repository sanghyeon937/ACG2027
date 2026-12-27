
# Experiment 3 agents again: every judge searches with its probabilities rescaled to four mean levels; keeps only the 36 x 36 score matrices
import sys,os,time,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,sys.argv[1]); import acg
T6,T4O,RUN=sys.argv[2:5]; LV=['0.45','0.60','0.75','0.90']; AG=[(k,l,i) for k in 'zp' for l in 'HL' for i in range(1,10)]
def mvs(g): return np.array([np.fromfile(T4O+f'{g}_{a[0]}{a[1]}_{a[2]}.own','<f4').reshape(-1,3*acg.A_[g])[:,:acg.A_[g]].argmax(1) for a in AG])
SET={g:acg.rset(RUN+g+'_T.set',g) for g in('c4','ot')}; MV={g:mvs(g) for g in SET}
def job(x):
    g,j=x; a=AG[j]; nm=f'{g}_{a[0]}{a[1]}_{a[2]}'; out=T6+nm+'.npz'
    if os.path.exists(out): return
    t=time.time(); subprocess.run(['nice','-n','3',T6+g+'_c','dumpT',T4O+nm+'.tnet',RUN+g+'_T.set',T6+nm+'.bin','100']+LV,check=True)
    n=12000; z=np.fromfile(T6+nm+'.bin','<f4').reshape(4,n,2,acg.A_[g]); os.remove(T6+nm+'.bin'); ix=np.arange(n); S=SET[g]; same=np.zeros((4,36)); tol=np.zeros((4,36)); jr=np.zeros(4)
    for l in range(4):
        N,Q=z[l,:,0],z[l,:,1]; b=N.argmax(1); jr[l]=(S['v'][ix,b]==S['best']).mean()
        for i in range(36): m=MV[g][i]; same[l,i]=(b==m).mean(); tol[l,i]=((N[ix,m]>0)&(Q[ix,b]-Q[ix,m]<=.1)).mean()
    np.savez(T6+nm+'_tmp.npz',same=same,tol=tol,jr=jr); os.replace(T6+nm+'_tmp.npz',out); open(T6+'log','a').write(f'{nm} {time.time()-t:.0f}s\n')
with ThreadPoolExecutor(4) as e: list(e.map(job,[(g,j) for g in('c4','ot') for j in range(36)]))
open(T6+'log','a').write('GAMES DONE\n')
