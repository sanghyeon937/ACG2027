
# Chess, first 1,000 positions, 500 visits, start value of unvisited moves as in Lc0 (parent value minus 0.33 * sqrt(visited probability)); four Maia judges
import sys,os,pickle,time; C,T7,name=sys.argv[1:4]; sys.path.insert(0,C); os.nice(3)
import chess,cz_fpu as cz
out=T7+f'fpu500_{name}.pkl'
if not os.path.exists(out):
    D=pickle.load(open(C+'ord.pkl','rb'))[:1000]; t=time.time(); R=cz.run(cz.Net(C+name+'.pb.gz'),[chess.Board(q[1]) for q in D],500,{100,500}); pickle.dump(R,open(out+'.tmp','wb')); os.replace(out+'.tmp',out); open(T7+'logc','a').write(f'{name} {time.time()-t:.0f}s\n')
