
# Own search (100 visits) of the nine networks not yet run on the new 2,000 positions; the other four were run as judges in plan 5
import sys,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor
C,T10=sys.argv[1:3]; J=['lc0-752187','lc0-591226','lc0-703810','lc0-744204','maia-1200','maia-1400','maia-1600','maia-1700','maia-1800']
def log(s): open(T10+'log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
def go(n):
    out=T10+f'own_{n}.pkl'; t=time.time()
    if os.path.exists(out): return
    r=subprocess.run([sys.executable,C+'czrun.py',C+n+'.pb.gz',C+'ord3.pkl',out,'100','own'],capture_output=True,text=True); log(f'{n} {time.time()-t:.0f}s exit {r.returncode}'+('' if r.returncode==0 else ' '+r.stderr[-300:]))
log('start')
with ThreadPoolExecutor(4) as e: list(e.map(go,J))
log('DONE')
