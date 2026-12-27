
# Maia judges with longer searches (plan 7): the same search as before (cz.py), more visits, visit counts saved at several marks
import sys,os,pickle,time,gc
C,name,posf,which,out,marks,batch,limit=sys.argv[1:9]; sys.path.insert(0,C); os.nice(5); gc.disable()
import numpy as np,chess,cz,resource
marks=[int(x) for x in marks.split(',')]; batch=int(batch); D=pickle.load(open(posf,'rb')); ix=[i for i,q in enumerate(D) if which=='all' or max(q[2].values())==0]
if int(limit)>0: ix=ix[:int(limit)]
n=cz.Net(C+name+'.pb.gz'); part=out+'.part'; R=pickle.load(open(part,'rb')) if os.path.exists(part) else []; t=time.time(); s0=len(R)
for s in range(len(R),len(ix),batch):
    R+=cz.run(n,[chess.Board(D[i][1]) for i in ix[s:s+batch]],max(marks),set(marks),batch=batch); pickle.dump(R,open(part+'.tmp','wb')); os.replace(part+'.tmp',part)
    print(time.strftime('%H:%M:%S'),name,len(R),'/',len(ix),'%.0f s'%(time.time()-t),'%.2f ms per visit'%(1000*(time.time()-t)/((len(R)-s0)*max(marks))),'%.2f GB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
pickle.dump(dict(ix=ix,marks=marks,R=R),open(out+'.tmp','wb')); os.replace(out+'.tmp',out); os.remove(part)
