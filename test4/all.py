
import sys,subprocess
from concurrent.futures import ThreadPoolExecutor
A,T6,T4O,RUN,C=sys.argv[1:6]; E=open(T6+'err','a')
subprocess.run([sys.executable,T6+'t6.py',A,T6,T4O,RUN],stderr=E,check=True)
J=[(n,k) for k in('flat','own') for n in('maia-1100','maia-1300','maia-1500','maia-1900')]
with ThreadPoolExecutor(4) as e: list(e.map(lambda j:subprocess.run([sys.executable,T6+'cz6.py',C,T6,*j],stderr=E,check=True),J))
open(T6+'log','a').write('ALL DONE\n')
