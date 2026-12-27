
import sys,os,pickle,time; C,T5,name=sys.argv[1:4]; sys.path.insert(0,C); os.nice(3)
import chess,cz
D=pickle.load(open(C+'ord.pkl','rb'))[:1000]; B=[chess.Board(q[1]) for q in D]; t=time.time(); R=cz.run(cz.Net(C+name+'.pb.gz'),B,500,{100,500}); out=T5+'v500_'+name+'.pkl'; pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out); open(T5+'logv','a').write(f'{name} {time.time()-t:.0f}s\n')
