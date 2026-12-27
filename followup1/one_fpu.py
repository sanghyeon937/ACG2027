
import sys,os,pickle,time; C,T5,name=sys.argv[1:4]; sys.path.insert(0,C); os.nice(3)
import chess,cz_fpu as cz
out=T5+'fpu_'+name+'.pkl'
if not os.path.exists(out):
    D=pickle.load(open(C+'ord.pkl','rb'))[:2000]; B=[chess.Board(q[1]) for q in D]; t=time.time(); R=cz.run(cz.Net(C+name+'.pb.gz'),B,100,{100}); pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out); open(T5+'logc','a').write(f'{name} {time.time()-t:.0f}s\n')
