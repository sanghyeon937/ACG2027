
import subprocess,os,time,sys,glob,numpy as np
X=sys.argv[1]; M=sys.argv[2]; NW=int(sys.argv[3]); R=X+'run/'; os.makedirs(R,exist_ok=True); log=open(X+'run.log','a',buffering=1)
def say(*a): print(time.strftime('%H:%M:%S'),*a,file=log)
def pool(cmds,nw=NW):
    run=[]; todo=[c for c in cmds if not os.path.exists(c[1])]; n=len(todo)
    while todo or run:
        for p,o in list(run):
            if p.poll() is not None:
                run.remove((p,o))
                if p.returncode: say('FAILED',o); sys.exit(1)
                os.replace(o+'.tmp',o); say('done',os.path.basename(o),'left',len(todo)+len(run))
        while todo and len(run)<nw: c,o=todo.pop(0); run.append((subprocess.Popen([x.replace('OUT',o+'.tmp') for x in c],stdout=subprocess.DEVNULL),o))
        time.sleep(.1)
G={'c4':(20,'12 24','25 36',6100,6200,8100,8200),'ot':(16,'16 25','26 31',6300,6400,8300,8400)}
rd=lambda p:np.fromfile(p,dtype=np.uint8).reshape(-1,72)
key=lambda P:P[:,:16].copy().view(np.uint64)@np.array([0x9E3779B97F4A7C15,0xC2B2AE3D27D4EB4F],dtype=np.uint64)
# new positions, none of them used before
pool([([X+g+'_k','gen','OUT',str(G[g][5]+s),'4300']+G[g][1].split(),R+f'{g}_Tr{s}.bin') for g in G for s in (1,2,3)]+[([X+g+'_k','gen','OUT',str(G[g][6]+1),'3300']+G[g][2].split(),R+f'{g}_Er1.bin') for g in G])
for g in G:
    old=np.concatenate([key(rd(f)) for f in glob.glob(M+g+'_[TE]7*.bin')]+[key(rd(f)) for f in glob.glob(M+g+'_*_O.set')])
    for r,n in (('T',12000),('E',3000)):
        o=R+f'{g}_{r}.set'
        if os.path.exists(o): continue
        P=np.concatenate([rd(f) for f in sorted(glob.glob(R+f'{g}_{r}r*.bin'))]); k=key(P); _,u=np.unique(k,return_index=True); P=P[np.sort(u)]; P=P[~np.isin(key(P),old)]; P=P[np.random.default_rng(8800+(g=='ot')).permutation(len(P))[:n]]; assert len(P)==n,(g,r,len(P)); P.tofile(o)
say('positions ready')
def stage(tag,binT,binS,cnt,ppo,az):
    A=[(k,i) for i in range(1,cnt+1) for k in 'zp']
    pool([([X+g+binT,'train',k,str((G[g][3] if k=='p' else G[g][4])+i+(50 if tag else 0))]+(ppo if k=='p' else az).split()+[str(G[g][0]),'OUT'],R+f'{g}{tag}_{k}_{i}.net') for k,i in A for g in G])
    say('trained',tag or '128')
    pool([([X+g+binS,'gen','OUT',str((G[g][3] if k=='p' else G[g][4])+i+500+(50 if tag else 0)),'500']+G[g][1].split()+[R+f'{g}{tag}_{k}_{i}.net',str(G[g][0])],R+f'{g}{tag}_{k}_{i}_Or.set') for k,i in A for g in G])
    for g in G:
        o=R+f'{g}{tag}_O.set'
        if not os.path.exists(o): P=np.concatenate([rd(R+f'{g}{tag}_{k}_{i}_Or.set') for k,i in A]); _,u=np.unique(P[:,:16],axis=0,return_index=True); P=P[np.sort(u)]; P[np.random.default_rng(8900+(g=='ot')).permutation(len(P))].tofile(o)
    pool([([X+g+binS,'dump',R+f'{g}{tag}_{k}_{i}.net',R+(f'{g}_{r}.set' if r!='O' else f'{g}{tag}_O.set'),'OUT','99999','100','1000'],R+f'{g}{tag}_{k}_{i}_{r}.bin') for k,i in A for g in G for r in 'TEO'])
    pool([([X+g+binS,R+f'{g}{tag}_{k}_{i}.net',R+f'{g}_T.set','OUT','0.45','0.60','0.75','0.90'] and [X+g+binS,'eval',R+f'{g}{tag}_{k}_{i}.net',R+f'{g}_T.set','OUT','0.45','0.60','0.75','0.90'],R+f'{g}{tag}_{k}_{i}_T.csv') for k,i in A for g in G])
    for g in G:
        o=R+f'{g}{tag}_match.txt'
        if os.path.exists(o): continue
        L=[]
        for i in range(1,cnt+1):
            for j in range(1,cnt+1): L.append(f'{i} {j} '+subprocess.run([X+g+binS,'match',R+f'{g}{tag}_z_{i}.net',R+f'{g}{tag}_p_{j}.net','500',str(9000+100*i+j),str(G[g][0])],capture_output=True,text=True).stdout)
        open(o,'w').write(''.join(L))
    say('finished stage',tag or '128')
stage('','_k','_k',8,'10000000 0.02','3000000 64')
stage('w','_w256','_w256',6,'30000000 0.02','10000000 64')
say('ALL DONE')
