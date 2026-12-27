
import sys,os,pickle; H=os.path.dirname(os.path.abspath(__file__))+'/'; C=H+'../../chess/'; sys.path.insert(0,C); import pos,glob
d=[x for x in {os.path.dirname(f) for f in glob.glob(C+'**/KQvK.rtbw',recursive=True)}][0]; T=pos.tb(d); ban=set()
for f in ('gen','crit','gold','dev3','dev4','ord','ord2'): ban|={q[1] for q in pickle.load(open(C+f+'.pkl','rb'))}
o=pos.make(pos.C4,90,2029,T,tries=20000,ban=ban)[:2000]; pickle.dump(o,open(H+'ord3.pkl','wb')); print(len(o),len({q[1] for q in o}),len(ban&{q[1] for q in o}))
