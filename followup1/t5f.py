
import subprocess,sys,os,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
R0=sys.argv[1]; T5=R0+'t5/'; OUT=R0+'t4/out/'; A=dict(c4=7,ot=36); os.nice(2)
def one(j):
    g,k,l,i=j; b=f'{g}_{k}{l}_{i}'; f=T5+b+'_flat.npz'
    if os.path.exists(f): return
    t=time.time(); tmp=T5+b+'_flat.tmp'; subprocess.run([R0+'t4/'+g+'_flat','dump',OUT+b+'.tnet',R0+'run/'+g+'_T.set',tmp,'99999','700'],check=True)
    a=A[g]; z=np.fromfile(tmp,'<f4').reshape(-1,3*a); np.savez_compressed(T5+b+'_flat',N=z[:,a:2*a].astype(np.uint16),Q=z[:,2*a:].astype(np.float32 if g=='c4' else np.float16)); os.remove(tmp)
    open(T5+'logf','a').write(f'{b} {time.time()-t:.0f}s\n')
J=[(g,k,l,i) for i in range(1,10) for l in 'HL' for g in ('c4','ot') for k in 'zp']
with ThreadPoolExecutor(4) as e: list(e.map(one,J))
open(T5+'logf','a').write('DONE\n')
