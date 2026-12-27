
# Plan 7: four Maia judges, first 1,000 visits on all 2,000 positions, then 10,000 visits on the 600 drawn ones
import sys,subprocess,time
from concurrent.futures import ThreadPoolExecutor
C,T=sys.argv[1:3]; J=['maia-1100','maia-1300','maia-1500','maia-1900']
def log(s): open(T+'log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
def go(a):
    n,which,marks,batch=a; out=T+f'{n}_{which}.pkl'; t=time.time()
    r=subprocess.run([sys.executable,T+'long.py',C,n,C+'ord.pkl',which,out,marks,batch,'0'],stdout=open(T+f'{n}_{which}.out','a'),stderr=subprocess.PIPE,text=True); log(f'{n} {which} {time.time()-t:.0f}s exit {r.returncode}'+('' if r.returncode==0 else ' '+r.stderr[-400:]))
log('start')
for job in (('all','100,300,500,1000','32'),('drawn','100,1000,3000,10000','8')):
    with ThreadPoolExecutor(4) as e: list(e.map(go,[(n,)+job for n in J]))
log('DONE')
