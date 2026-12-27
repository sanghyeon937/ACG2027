
import sys,os,pickle,time; C,T,T12,name,n0,n1,sims,batch=sys.argv[1:9]; sys.path[:0]=[T,C]; import numpy as np,chess,cz,czfast
n0,n1,sims,batch=map(int,(n0,n1,sims,batch)); D=pickle.load(open(C+'ord.pkl','rb')); ix=[i for i,q in enumerate(D) if max(q[2].values())==0]; net=cz.Net(C+name+'.pb.gz'); mk={100,1000,3000,10000}; mk={m for m in mk if m<=sims}
t=time.time(); R=czfast.run(net,[chess.Board(D[i][1]) for i in ix[n0:n1]],sims,mk,batch=batch); dt=time.time()-t
A=pickle.load(open(T12+name+'_all.pkl','rb')); part=T12+name+'_drawn.pkl.part'; B=pickle.load(open(part,'rb')) if os.path.exists(part) else []
print(name,len(R),'positions','%.0f s, %.3f ms per visit'%(dt,1000*dt/len(R)/sims)); ms=sorted(mk); same={m:0 for m in ms}; dN={m:0 for m in ms}; num={m:0 for m in ms}; top={m:0 for m in ms}
for h,r in enumerate(R):
    i=ix[n0+h]; a=A['R'][i]; assert a['mv']==r['mv']
    for m,(N,Q) in zip(ms,r['marks']):
        ref=a['marks'][A['marks'].index(m)][0] if m in A['marks'] else (B[n0+h]['marks'][[100,1000,3000,10000].index(m)][0] if n0+h<len(B) else None)
        if ref is None: continue
        num[m]+=1; same[m]+=np.array_equal(ref,N); dN[m]=max(dN[m],np.abs(ref-N).max()/m); top[m]+=ref.argmax()==N.argmax()
for m in ms: print('  mark',m,'compared',num[m],'identical visit counts',same[m],'same top move',top[m],'largest difference in share of visits %.4f'%dN[m])
