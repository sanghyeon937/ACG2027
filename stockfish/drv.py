
import subprocess,sys,os,time
C,S=sys.argv[1:3]; q=[]; log=lambda s:open(S+'drv.log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
os.makedirs(S+'out',exist_ok=True)
for s in ('ord','gen','crit'):
    ps=[]
    for k in range(4):
        o=S+f'out/{s}_{k}.pkl'
        if not os.path.exists(o): ps.append(subprocess.Popen([sys.executable,S+'sfrun.py',C+s+'.pkl',o,str(k),'4',S+'stockfish']))
    log(s+' stockfish '+str([p.wait() for p in ps]))
