
import subprocess,sys,os,time
C,S=sys.argv[1:3]; N=sys.argv[3:]; log=lambda s:open(S+'chain.log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
r=subprocess.run([sys.executable,C+'mkord2.py'],capture_output=True,text=True); log('positions '+r.stdout.strip()+r.stderr[-300:])
ps=[subprocess.Popen([sys.executable,S+'sfrun.py',C+'ord2.pkl',S+f'out/ord2_{k}.pkl',str(k),'4',S+'stockfish']) for k in range(4)]; log('stockfish '+str([p.wait() for p in ps]))
q=list(N); ps=[]
while q or ps:
    ps=[p for p in ps if p.poll() is None]
    while q and len(ps)<4: n=q.pop(0); ps.append(subprocess.Popen([sys.executable,S+'valplay.py',n,S+f'val2_{n}.pkl','ord2'],stderr=open(S+'val.err','a')))
    time.sleep(.5)
log('done')
