
import subprocess,os,sys,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
A,R,T,C,names=sys.argv[1:6]; O=T+'out/'; os.nice(2)
RO=dict(c4=20,ot=16); NI=dict(c4=84,ot=72); PA=dict(z='64',p='0.02')
MV=dict(c4=dict(z=dict(H=3000000,L=1000000),p=dict(H=10000000,L=3333333)),ot=dict(z=dict(H=3000000,L=100000),p=dict(H=10000000,L=333333)))
def log(s): open(T+'t4.log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
def one(j):
    g,k,l,i=j; b=O+f'{g}_{k}{l}_{i}'
    if os.path.exists(b+'.force'): return
    t=time.time(); subprocess.run([A+g+'_k','train',k,str(40000+(1000 if l=='L' else 0)+(5000 if k=='p' else 0)+i),str(MV[g][k][l]),PA[k],str(RO[g]),b+'.net'],check=True); t1=time.time()-t
    x=np.fromfile(b+'.net','<f4'); p=NI[g]*128+128; y=x.copy(); y[p:p+16384]=x[p:p+16384].reshape(128,128).T.ravel(); y.tofile(b+'.tnet')
    for s,e in (('T','own'),('E','late')): subprocess.run([A+g+'_f128','dump',b+'.tnet',R+g+f'_{s}.set',b+'.'+e,'99999','100'],check=True)
    subprocess.run([T+g+'_flat','dump',b+'.tnet',R+g+'_T.set',b+'.flat','99999','100'],check=True)
    subprocess.run([A+g+'_f128','force',b+'.tnet',R+g+'_T.set',b+'.ftmp','100'],check=True); os.replace(b+'.ftmp',b+'.force'); log(f'{g} {k}{l} {i} train {t1:.0f}s all {time.time()-t:.0f}s')
def cz(n):
    t=time.time(); subprocess.run([sys.executable,T+'czflat.py',C,n,C+'ord.pkl','2000',O+f'cz_{n}.pkl'],check=True,stderr=open(T+'cz.err','a')); log(f'chess {n} {time.time()-t:.0f}s')
J=[(g,k,l,i) for i in range(1,10) for l in 'HL' for g in ('c4','ot') for k in 'zp']
def safe(f,x):
    try: f(x)
    except Exception as e: log('FAILED '+repr(e)[:200])
log('start')
with ThreadPoolExecutor(4) as e: list(e.map(lambda j:safe(one,j),J))
log('agents done')
with ThreadPoolExecutor(4) as e: list(e.map(lambda n:safe(cz,n),names.split(',')))
log('ALL DONE')
