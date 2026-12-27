
import sys,os,pickle; C,T9,name,T=sys.argv[1:5]; sys.path.insert(0,C); os.nice(3)
import chess,cz
D=pickle.load(open(C+'ord.pkl','rb')); out=T9+f'maia_{T}_{name}.pkl'
R=cz.run(cz.Net(C+name+'.pb.gz'),[chess.Board(q[1]) for q in D],100,{100},temp=float(T)); pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out)
