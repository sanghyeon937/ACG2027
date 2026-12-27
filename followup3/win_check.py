# Connect Four: own search with a check for moves that win at once at EVERY node, the graded position included.
# gxs.c with WINCHK=1 checks the nodes below the graded position; the graded position itself is checked here.
# compile: gcc -O3 -march=native -ffast-math -DGAME=1 -DHID=128 -o c4_s128 ../test5/settings_and_measures/gxs.c -lm      (HID=256 for Experiment 2)
# usage: python win_check.py <gxs program> <network .net> <positions .set>      prints accuracy and scores with 100 and 1,000 visits
# e.g. python win_check.py ./c4_s128 ../two_games/networks/c4_p_1.net ../two_games/positions/c4_O.set      (values of all agents: win_everynode.csv)
import sys,os,subprocess,tempfile,numpy as np
def bits(p):
    P=np.fromfile(p,dtype=np.uint8).reshape(-1,72); return P[:,:16].copy().view('<u8')
def win4(b):                                            # b: arrays of uint64 stones
    r=np.zeros(len(b),bool)
    for s in (1,6,7,8): m=b&(b>>np.uint64(s)); r|=(m&(m>>np.uint64(2*s)))!=0
    return r
def immed(p):                                           # for every column: does the side to move win at once?
    B=bits(p); me,op=B[:,0],B[:,1]; full=me|op; W_=np.zeros((len(B),7),bool)
    for c in range(7):
        col=np.uint64(((1<<6)-1)<<(7*c)); bot=np.uint64(1<<(7*c)); t=((full&col)+bot)&col            # next free cell of the column (0 when full)
        W_[:,c]=(t!=0)&win4(me|t)
    return W_
def ready(net):                                         # the 128-unit program reads the second layer transposed
    x=np.fromfile(net,'<f4'); H=128; p=84*H+H
    if not net.endswith('.net') or x.size!=84*H+H+H*H+H+8*H+8: return net
    y=x.copy(); y[p:p+H*H]=x[p:p+H*H].reshape(H,H).T.ravel(); f=tempfile.mktemp('.tnet'); y.tofile(f); return f
def share(N,a):                                  # same-move credit, ties shared
    ix=np.arange(len(a)); m=N.max(1); t=(N==m[:,None]); return np.where(N[ix,a]==m,1/t.sum(1),0.)
def dump(prog,net,sets,win):
    n=os.path.getsize(sets)//72; f=tempfile.mktemp(); subprocess.run([prog,'dump',net,sets,f,str(n),'100','1000'],check=True,env=dict(os.environ,WINCHK='1' if win else '0')); z=np.fromfile(f,'<f4').reshape(n,35); os.remove(f)
    return z[:,:7],{100:z[:,7:14],1000:z[:,21:28]}
if __name__=='__main__':
    prog,net,sets=sys.argv[1:4]; net=ready(net); W=immed(sets); has=W.any(1); P,N0=dump(prog,net,sets,False); P1,N1=dump(prog,net,sets,True); a=P.argmax(1); assert (a==P1.argmax(1)).all()
    print('positions',len(a),'with a move that wins at once %.1f%%'%(100*has.mean()))
    for k in (100,1000): s=share(N1[k],a); r=np.where(has,share(np.where(W,N1[k]+1e-3,-1.),a),s); print(k,'visits: without the check %.2f, below the graded position %.2f, at every node %.2f'%(100*share(N0[k],a).mean(),100*s.mean(),100*r.mean()))
