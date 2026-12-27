
import sys,os,pickle; H=os.path.dirname(os.path.abspath(__file__))+'/'; sys.path.insert(0,H); import pos,glob
d=[x for x in {os.path.dirname(f) for f in glob.glob(H+'**/KQvK.rtbw',recursive=True)}][0]; T=pos.tb(d); ban=set()
for f in ('gen','crit','gold','dev3','dev4','ord'): ban|={q[1] for q in pickle.load(open(H+f+'.pkl','rb'))}
o=pos.make(pos.C4,90,2028,T,tries=20000,ban=ban)[:2000]; pickle.dump(o,open(H+'ord2.pkl','wb')); print(len(o),len({q[1] for q in o}),len(ban&{q[1] for q in o}))
