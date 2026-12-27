# Plan 7, second stage, with the faster program: 600 drawn positions, 10,000 visits, visit counts saved at 100, 1,000, 3,000 and 10,000
import sys,os,pickle,time; C,T,name,posf,out,batch=sys.argv[1:7]; sys.path[:0]=[T,C]; os.nice(5); import numpy as np,chess,cz,czfast,resource
batch=int(batch); marks=[100,1000,3000,10000]; D=pickle.load(open(posf,'rb')); ix=[i for i,q in enumerate(D) if max(q[2].values())==0]; n=cz.Net(C+name+'.pb.gz'); part=out+'.fastpart'; R=pickle.load(open(part,'rb')) if os.path.exists(part) else []; t=time.time(); s0=len(R)
for s in range(s0,len(ix),batch):
    R+=czfast.run(n,[chess.Board(D[i][1]) for i in ix[s:s+batch]],max(marks),set(marks),batch=batch); pickle.dump(R,open(part+'.tmp','wb')); os.replace(part+'.tmp',part)
    print(time.strftime('%H:%M:%S'),name,len(R),'/',len(ix),'%.0f s'%(time.time()-t),'%.2f ms per visit'%(1000*(time.time()-t)/((len(R)-s0)*max(marks))),'%.2f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
pickle.dump(dict(ix=ix,marks=marks,R=R),open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
