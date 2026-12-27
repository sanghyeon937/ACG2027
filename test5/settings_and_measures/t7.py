
# Experiment 3 again with other search settings (first 6,000 positions): start value of unvisited moves (parent mean), c = 0.75 and 3, and a check for moves that win at once
import sys,os,time,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
A,T7,T4O,R0=sys.argv[1:5]; sys.path.insert(0,A); import acg
NP=6000; AG=[(k,l,i) for k in 'zp' for l in 'HL' for i in range(1,10)]
for g in ('c4','ot'): open(T7+g+'_T6.set','wb').write(open(R0+g+'_T.set','rb').read()[:72*NP])
MV={g:np.array([np.fromfile(T4O+f'{g}_{a[0]}{a[1]}_{a[2]}.own','<f4').reshape(-1,3*acg.A_[g])[:NP,:acg.A_[g]].argmax(1) for a in AG]) for g in ('c4','ot')}
SETS=dict(base={},fpu={'FPU':'1'},c075={'CPUCT':'0.75'},c3={'CPUCT':'3'},win={'WINCHK':'1'})
ix=np.arange(NP); S={g:acg.rset(T7+g+'_T6.set',g) for g in ('c4','ot')}
def job(x):
    s,g,j=x; a=AG[j]; nm=f'{g}_{a[0]}{a[1]}_{a[2]}'; out=T7+f'{s}_{nm}.npz'
    if os.path.exists(out): return
    AC=acg.A_[g]; env=dict(os.environ,**SETS[s]); f=T7+f'{s}_{nm}'
    subprocess.run(['nice','-n','3',T7+g+'_s128','dump',T4O+nm+'.tnet',T7+g+'_T6.set',f+'.bin',str(NP),'100','700'],check=True,env=env)
    z=np.fromfile(f+'.bin','<f4').reshape(NP,5*AC); os.remove(f+'.bin'); M=MV[g]; o={}
    for t,(N,Q) in (('100',(z[:,AC:2*AC],z[:,2*AC:3*AC])),('700',(z[:,3*AC:4*AC],z[:,4*AC:]))):
        top=N==N.max(1,keepdims=True); w=top/top.sum(1,keepdims=True); b=N.argmax(1)
        o['same'+t]=np.array([w[ix,m].mean() for m in M]); o['tol'+t]=np.array([((N[ix,m]>0)&(Q[ix,b]-Q[ix,m]<=.1)).mean() for m in M]); o['unv'+t]=np.array([(N[ix,m]==0)[S[g]['v'][ix,m]==S[g]['best']].mean() for m in M]); o['jr'+t]=(S[g]['v'][ix,b]==S[g]['best']).mean()
    subprocess.run(['nice','-n','3',T7+g+'_s128','force',T4O+nm+'.tnet',T7+g+'_T6.set',f+'.frc','100'],check=True,env=env)
    v=np.fromfile(f+'.frc','<f4').reshape(NP,AC); os.remove(f+'.frc'); mx=v.max(1); o['sep']=np.array([(v[ix,m]>=mx-.1).mean() for m in M])
    np.savez(out+'.tmp.npz',**o); os.replace(out+'.tmp.npz',out); open(T7+'log','a').write(f'{s} {nm}\n')
J=[(s,g,j) for s in ('base','fpu','win','c075','c3') for g in ('c4','ot') if not (s=='win' and g=='ot') for j in range(36)]
with ThreadPoolExecutor(4) as e: list(e.map(job,J))
open(T7+'log','a').write('DONE\n')
