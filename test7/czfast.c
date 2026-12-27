// The two loops of cz.run that walk the tree: choosing a move at every node and adding a result to every edge of the path.
// Positions, moves, probabilities and values still come from Python (cz.py, python-chess, PyTorch); all arrays live in numpy.
#include <stdint.h>
#include <string.h>
#include <math.h>
static int64_t*e0; static int32_t*nm,*par,*ch,*pn,*pk,*pl; static float*term,*P,*N,*W; static int8_t*ist,*turn,*epk; static uint64_t*raw; static int pmax;
void bind(int64_t*a,int32_t*b,int32_t*c,int32_t*d,float*e,float*f,float*g,float*h,int8_t*i,int8_t*j,int8_t*k,uint64_t*l,int32_t*m,int32_t*n,int32_t*o,int p){e0=a;nm=b;par=c;ch=d;term=e;P=f;N=g;W=h;ist=i;turn=j;epk=k;raw=l;pn=m;pk=n;pl=o;pmax=p;}
static int same(int x,int y){return turn[x]==turn[y]&&epk[x]==epk[y]&&!memcmp(raw+12*(int64_t)x,raw+12*(int64_t)y,96);}
int isrep(int p,int y){for(int x=p;x>=0;x=par[x])if(same(x,y))return 1; return 0;}      // does position y stand on the path from p up to the root?
void back(int i,double val){int32_t*n=pn+(int64_t)i*pmax,*k=pk+(int64_t)i*pmax; for(int j=pl[i]-1;j>=0;j--){val=-val; int64_t e=e0[n[j]]+k[j]; N[e]+=1; W[e]+=(float)val;}}
int descend(int nr,const int32_t*roots,float cp,int32_t*oi,int32_t*op,int32_t*ok){int c=0;           // one walk from every root; new edges are handed to Python, the rest is finished here
  for(int i=0;i<nr;i++){int x=roots[i],d=0; int32_t*n=pn+(int64_t)i*pmax,*k=pk+(int64_t)i*pmax;
    for(;;){int64_t e=e0[x]; int m=nm[x],b=0; float s=0,bs=-INFINITY; for(int j=0;j<m;j++)s+=N[e+j]; float sq=(float)sqrt((double)(1+s));
      for(int j=0;j<m;j++){float q=N[e+j]>0?W[e+j]/N[e+j]:0.f; float a=cp*P[e+j]; a=a*sq; a=a/(1.f+N[e+j]); q=q+a; if(q>bs){bs=q;b=j;}}
      if(d>=pmax)return -1; n[d]=x; k[d]=b; pl[i]=++d; int y=ch[e+b];
      if(y==-2){back(i,0.0);break;} if(y==-1){oi[c]=i;op[c]=x;ok[c]=b;c++;break;} if(ist[y]){back(i,term[y]);break;} x=y;}}
  return c;}
void hist(int n,const int32_t*x,uint64_t*h){for(int i=0;i<n;i++){int y=x[i]; for(int t=0;t<8;t++){memcpy(h+96*(int64_t)i+12*t,raw+12*(int64_t)y,96); if(par[y]>=0)y=par[y];}}}
