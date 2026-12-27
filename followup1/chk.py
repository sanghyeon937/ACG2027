
import sys,os,time,subprocess
from concurrent.futures import ThreadPoolExecutor
C,T5=sys.argv[1:3]
while not (os.path.exists(T5+'logf') and 'DONE' in open(T5+'logf').read()): time.sleep(2)
def fpu(n): subprocess.run([sys.executable,T5+'one_fpu.py',C,T5,n],stderr=open(T5+'cerr','a'))
def sep(n):
    t=time.time(); out=T5+'sep_'+n+'.pkl'
    if not os.path.exists(out): subprocess.run([sys.executable,C+'czforce.py',C+n+'.pb.gz',T5+'ord2000.pkl',out,'25'],stderr=open(T5+'cerr','a'))
    open(T5+'logc','a').write(f'sep {n} {time.time()-t:.0f}s\n')
J=[(fpu,f'maia-{k}00') for k in range(11,20)]+[(sep,f'maia-{k}00') for k in (11,19,15,13,17)]+[(fpu,'lc0-703810'),(fpu,'lc0-744204')]
with ThreadPoolExecutor(4) as e: list(e.map(lambda j:j[0](j[1]),J))
open(T5+'logc','a').write('DONE\n')
