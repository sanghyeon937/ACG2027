
# New 2,000 chess positions: four Maia judges, three ways to grade; and the top move of all 13 networks (criteria in the plan file, written before this run)
import sys,os,pickle,time,subprocess,zlib
from concurrent.futures import ThreadPoolExecutor
C,T8=sys.argv[1:3]; POS=C+'ord3.pkl'; M4=['maia-1100','maia-1300','maia-1500','maia-1900']; NM=[f'maia-{k}00' for k in range(11,20)]+['lc0-591226','lc0-703810','lc0-744204','lc0-752187']
def log(s): open(T8+'log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
def go(j):
    k,n=j; t=time.time(); out=T8+f'{k}_{n}.pkl'
    if os.path.exists(out): return
    if k=='own': q=[sys.executable,C+'czrun.py',C+n+'.pb.gz',POS,out,'100','own']
    elif k=='sep': q=[sys.executable,C+'czforce.py',C+n+'.pb.gz',POS,out,'25']
    else: q=[sys.executable,T8+'one.py',C,T8,n,k]
    r=subprocess.run(q,capture_output=True,text=True); log(f'{k} {n} {time.time()-t:.0f}s exit {r.returncode}'+('' if r.returncode==0 else ' '+r.stderr[-300:]))
J=[('top',n) for n in NM]+[('own',n) for n in M4]+[('sep',n) for n in M4]+[('flat',n) for n in M4]
with ThreadPoolExecutor(4) as e: list(e.map(go,J))
log('DONE')
