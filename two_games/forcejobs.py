
import subprocess,sys,os,time
X,R=sys.argv[1:3]; os.nice(8); ps=[]; q=[(g,k,i,s) for s in ('T','O') for g in ('c4','ot') for i in range(1,9) for k in 'pz']
while q or ps:
    for p,o in list(ps):
        if p.poll() is not None: ps.remove((p,o)); os.replace(o+'.tmp',o)
    while q and len(ps)<1:
        g,k,i,s=q.pop(0); o=R+f'{g}_{k}_{i}_{s}.force'
        if os.path.exists(o): continue
        ps.append((subprocess.Popen([X+g+'_f128','force',R+f'{g}_{k}_{i}.tnet',R+f'{g}_{s}.set',o+'.tmp','100']),o))
    time.sleep(.5)
