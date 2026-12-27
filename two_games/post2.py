
import subprocess,sys,os,time
X,R=sys.argv[1:3]
while 'ALL DONE' not in open(X+'run.log').read(): time.sleep(5)
ps=[]; q=[(g,k,i,s) for s in 'TE' for g in ('ot','c4') for i in range(1,7) for k in 'pz']
while q or ps:
    for p,o in list(ps):
        if p.poll() is not None: ps.remove((p,o)); os.replace(o+'.tmp',o)
    while q and len(ps)<4:
        g,k,i,s=q.pop(0); o=R+f'{g}w_{k}_{i}_{s}.force'
        if not os.path.exists(o): ps.append((subprocess.Popen([X+g+'_f256','force',R+f'{g}w_{k}_{i}.net',R+f'{g}_{s}.set',o+'.tmp','100']),o))
    time.sleep(.3)
open(X+'run.log','a').write(time.strftime('%H:%M:%S')+' FORCE DONE\n')
