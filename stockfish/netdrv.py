
import subprocess,sys,os,time
C,S=sys.argv[1:3]; N=['lc0-752187','lc0-591226','lc0-744204','lc0-703810']+[f'maia-{r}' for r in range(1100,2000,100)]
while not (os.path.exists(S+'drv.log') and 'crit stockfish' in open(S+'drv.log').read()): time.sleep(5)
q=list(N); ps=[]; log=lambda s:open(S+'net.log','a').write(time.strftime('%H:%M:%S ')+s+'\n'); log('start')
while q or ps:
    for p,n in list(ps):
        if p.poll() is not None: ps.remove((p,n)); log(f'{n} {p.returncode}')
    while q and len(ps)<4:
        n=q.pop(0); o=C+f'main/{n}_ord_own.pkl'
        if not os.path.exists(o): ps.append((subprocess.Popen([sys.executable,C+'czrun.py',C+n+'.pb.gz',C+'ord.pkl',o,'100','own'],stderr=open(S+'net.err','a')),n))
    time.sleep(1)
log('done')
