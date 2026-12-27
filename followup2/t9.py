
# Additional checks (post hoc, no training): (A) positions where all moves have the same result are kept, (B) one policy temperature for every judge, (C) the same in chess
import sys,os,time,subprocess,pickle,numpy as np
from concurrent.futures import ThreadPoolExecutor
A,T9,W=sys.argv[1:4]; sys.path.insert(0,A); import acg
T4O=A+'t4/out/'; RUN=A+'run/'; T7=A+'t7/'; ALLD=W+'/.cache/rev/out/'; C=W+'/.cache/chess/'
AG=[(k,l,i) for k in 'zp' for l in 'HL' for i in range(1,10)]
def log(s): open(T9+'log','a').write(time.strftime('%H:%M:%S ')+s+'\n')
def top(net,g,setf,n,env=None):                                      # the agents' own moves on a set
    AC=acg.A_[g]; f=T9+f'mv_{os.path.basename(net)}_{os.path.basename(setf)}.bin'
    subprocess.run([T9+f'{g}_p128','dump',net,setf,f,str(n),'1'],check=True); z=np.fromfile(f,'<f4').reshape(n,3*AC); os.remove(f); return z[:,:AC].argmax(1)
SETF={('all',g):ALLD+f'{g}_all.set' for g in ('c4','ot')}; SETF.update({('six',g):T7+f'{g}_T6.set' for g in ('c4','ot')}); NN=dict(all=4000,six=6000)
nm=lambda g,a:f'{g}_{a[0]}{a[1]}_{a[2]}'
MV={}; ST={}
for (s,g),f in SETF.items():
    ST[s,g]=acg.rset(f,g); assert len(ST[s,g]['best'])==NN[s]; MV[s,g]=np.array([top(T4O+nm(g,a)+'.tnet',g,f,NN[s]) for a in AG])
pickle.dump(dict(MV=MV),open(T9+'mv.pkl','wb')); log('moves ready')
def grade(x):
    s,g,j,T=x; a=AG[j]; out=T9+f'{s}_{T}_{nm(g,a)}.npz'
    if os.path.exists(out): return
    AC=acg.A_[g]; n=NN[s]; ix=np.arange(n); env=dict(os.environ,PTEMP=str(T)); f=T9+f'{s}_{T}_{nm(g,a)}'; S=ST[s,g]; M=MV[s,g]; triv=S['nopt']==S['nleg']
    subprocess.run(['nice','-n','3',T9+f'{g}_p128','dump',T4O+nm(g,a)+'.tnet',SETF[s,g],f+'.bin',str(n),'100','700'],check=True,env=env)
    z=np.fromfile(f+'.bin','<f4').reshape(n,5*AC); os.remove(f+'.bin'); R={}
    for t,(N,Q) in (('100',(z[:,AC:2*AC],z[:,2*AC:3*AC])),('700',(z[:,3*AC:4*AC],z[:,4*AC:]))):
        tp=N==N.max(1,keepdims=True); w=tp/tp.sum(1,keepdims=True); b=N.argmax(1)
        R['same'+t]=np.array([w[ix,m] for m in M]); R['tol'+t]=np.array([(N[ix,m]>0)&(Q[ix,b]-Q[ix,m]<=.1) for m in M],float); R['jr'+t]=(w*(S['v']==S['best'][:,None])).sum(1)[None]
    subprocess.run(['nice','-n','3',T9+f'{g}_p128','force',T4O+nm(g,a)+'.tnet',SETF[s,g],f+'.frc','100'],check=True,env=env)
    v=np.fromfile(f+'.frc','<f4').reshape(n,AC); os.remove(f+'.frc'); mx=v.max(1); R['sep']=np.array([v[ix,m]>=mx-.1 for m in M],float); R['loss']=np.array([-(mx-v[ix,m]) for m in M])
    o={k:np.stack([x_.mean(1),x_[:,~triv].mean(1) if (~triv).any() else x_.mean(1)*0,x_[:,triv].mean(1) if triv.any() else x_.mean(1)*0]) for k,x_ in R.items()}
    np.savez(out+'.tmp.npz',**o); os.replace(out+'.tmp.npz',out)
def own(x):
    g,w,k,i,T=x; AC=acg.A_[g]; h=256 if w else 128; f=RUN+f'{g}{w}_{k}_{i}.'+('net' if w else 'tnet'); o=T9+f'own_{T}_{g}{w}_{k}_{i}.bin'; n=6000; ix=np.arange(n)
    subprocess.run(['nice','-n','3',T9+f'{g}_p{h}','dump',f,T7+g+'_T6.set',o,str(n),'100'],check=True,env=dict(os.environ,PTEMP=str(T))); z=np.fromfile(o,'<f4').reshape(n,3*AC); os.remove(o); m=z[:,:AC].argmax(1); N=z[:,AC:2*AC]; t=N==N.max(1,keepdims=True); S=ST['six',g]
    return x,(t[ix,m]/t.sum(1)).mean(),(S['v'][ix,m]==S['best']).mean(),z[:,:AC].max(1).mean()
def chess_(x):
    n,T=x; out=T9+f'maia_{T}_{n}.pkl'
    if os.path.exists(out): return
    t=time.time(); subprocess.run([sys.executable,T9+'cz9.py',C,T9,n,str(T)],check=True); log(f'chess {n} T={T} {time.time()-t:.0f}s')
with ThreadPoolExecutor(4) as e:
    own_=[e.submit(own,(g,w,k,i,T)) for T in (1.0,1.359,2.0) for g in ('c4','ot') for w,K in (('',8),('w',6)) for k in 'zp' for i in range(1,K+1)]
    pickle.dump([f.result() for f in own_],open(T9+'own12.pkl','wb')); log('own search, Exp. 1-2 done')
    list(e.map(grade,[('all',g,j,1.0) for g in ('c4','ot') for j in range(36)])); log('A done')
    list(e.map(grade,[('six',g,j,T) for T in (1.359,2.0) for g in ('c4','ot') for j in range(36)])); log('B done')
    list(e.map(chess_,[(n,T) for T in (1.359,2.0) for n in ('maia-1100','maia-1300','maia-1500','maia-1900')])); log('C done')
log('DONE'); print('DONE')
