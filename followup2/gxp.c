
// Two games with exactly solvable positions: Connect Four 7x6 (GAME=1) and Othello 6x6 (GAME=2).
// Exact answers by alpha-beta, PPO / AlphaZero-style self-play with random openings, and search teachers judged against exact answers.
// gcc -O3 -march=native -ffast-math -DGAME=1 -DHID=128 -o c4 gx.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef uint64_t u64;
#ifndef HID
#define HID 128
#endif
static u64 rs; static inline u64 rn(void){rs^=rs>>12;rs^=rs<<25;rs^=rs>>27;return rs*2685821657736338717ULL;}
static inline double ru(void){return (rn()>>11)*(1.0/9007199254740992.0);}
static double rnorm(void){return sqrt(-2*log(ru()+1e-300))*cos(6.283185307179586*ru());}
static void seedr(u64 s){rs=88172645463325252ULL^((s+1)*0x9E3779B97F4A7C15ULL); for(int i=0;i<20;i++)rn();}
#define PC __builtin_popcountll
#define CTZ __builtin_ctzll
typedef struct{u64 p,o;} S; // p: stones of the side to move, o: the other side
typedef struct{u64 k; int8_t lo,hi;} TT; static TT*tt; static u64 nodes=0;
static inline u64 mix(u64 a,u64 b){u64 h=(a*0x9E3779B97F4A7C15ULL)^(b*0xC2B2AE3D27D4EB4FULL); h^=h>>31; h*=0xD6E8FEB86659FD93ULL; return h^(h>>29);}
#if GAME==1
#define W 7
#define H 6
#define H1 7
#define CELLS 42
#define ACT 7
#define TTB 24
static inline u64 bot(int c){return 1ull<<(c*H1);} static inline u64 colm(int c){return ((1ull<<H)-1)<<(c*H1);}
static u64 FULL,BOTS; static const int ordc[7]={3,2,4,1,5,0,6};
static void ginit(void){FULL=BOTS=0; for(int c=0;c<W;c++){FULL|=colm(c);BOTS|=bot(c);}}
static S start(void){S s={0,0}; return s;}
static inline int cnt(const S*s){return PC(s->p|s->o);}
static inline int cellof(int i){return (i/H)*H1+i%H;}
static u64 legal(const S*s){u64 m=s->p|s->o; return (m+BOTS)&FULL;}            // set of target cells
static inline int act_of(int b){return b/H1;} static inline u64 bit_of(u64 L,int a){return L&colm(a);}
static int win(u64 p){u64 m; int s[4]={1,H1-1,H1,H1+1}; for(int i=0;i<4;i++){m=p&(p>>s[i]); if(m&(m>>(2*s[i])))return 1;} return 0;}
static int step(S*s,u64 b,int*res){ u64 np=s->p|b; if(win(np)){*res=1;return 2;} if(PC(np|s->o)==CELLS){*res=0;return 2;} u64 t=s->o; s->o=np; s->p=t; return 0;}
static inline u64 wins_of(u64 p,u64 mask){ u64 r=(p<<1)&(p<<2)&(p<<3); int d[3]={H1,H1-1,H1+1}; for(int i=0;i<3;i++){int s=d[i]; u64 q=(p<<s)&(p<<(2*s)); r|=q&(p<<(3*s)); r|=q&(p>>s); q=(p>>s)&(p>>(2*s)); r|=q&(p<<s); r|=q&(p>>(3*s));} return r&(FULL^mask); }
static int nega(u64 pos,u64 mask,int n,int al,int be){ nodes++; u64 poss=(mask+BOTS)&FULL, opp=pos^mask, ow=wins_of(opp,mask), forced=poss&ow;
  if(forced){ if(forced&(forced-1))return -1; poss=forced; } poss&=~(ow>>1); if(!poss)return -1; if(n>=CELLS-2)return 0;
  if(be>1)be=1; u64 key=pos+mask; TT*e=&tt[(key*0x9E3779B97F4A7C15ULL)>>(64-TTB)]; if(e->k==key+1){ if(e->lo>=be)return e->lo; if(e->hi<=al)return e->hi; if(e->lo==e->hi)return e->lo; if(e->lo>al)al=e->lo; if(e->hi<be)be=e->hi; }
  u64 mvs[W]; int sc[W],k=0; for(int i=0;i<W;i++){u64 m=poss&colm(ordc[i]); if(!m)continue; int q=PC(wins_of(pos|m,mask|m)); int j=k++; while(j>0&&sc[j-1]<q){sc[j]=sc[j-1];mvs[j]=mvs[j-1];j--;} sc[j]=q;mvs[j]=m;}
  int a0=al,b=-1; for(int i=0;i<k;i++){int v=-nega(opp,mask|mvs[i],n+1,-be,-al); if(v>b)b=v; if(v>al)al=v; if(al>=be)break;}
  int lo=-1,hi=1; if(b>=be)lo=b; else if(b<=a0)hi=b; else lo=hi=b; if(e->k==key+1){ if(e->lo>lo)lo=e->lo; if(e->hi<hi)hi=e->hi; } e->k=key+1; e->lo=lo; e->hi=hi; return b; }
static int solve(const S*s){ u64 mask=s->p|s->o; int n=PC(mask); if(n>=CELLS)return 0; if(wins_of(s->p,mask)&((mask+BOTS)&FULL))return 1; return nega(s->p,mask,n,-1,1); }
#else
#define CELLS 36
#define ACT 36
#define TTB 22
static u64 BRD; static void ginit(void){BRD=0; for(int r=1;r<=6;r++)for(int c=1;c<=6;c++)BRD|=1ull<<(8*r+c);}
static S start(void){S s; s.o=(1ull<<(8*3+3))|(1ull<<(8*4+4)); s.p=(1ull<<(8*3+4))|(1ull<<(8*4+3)); return s;}
static inline int cnt(const S*s){return PC(s->p|s->o);}
static inline int cellof(int i){return 8*(i/6+1)+i%6+1;}
static inline int act_of(int b){return (b/8-1)*6+b%8-1;} static inline u64 bit_of(u64 L,int a){return L&(1ull<<cellof(a));}
static const int DR[4]={1,8,9,7};
static u64 legalpo(u64 P,u64 O){ u64 E=BRD&~(P|O),L=0; for(int i=0;i<4;i++){int d=DR[i]; u64 x=(P<<d)&O; x|=(x<<d)&O; x|=(x<<d)&O; x|=(x<<d)&O; L|=(x<<d)&E; x=(P>>d)&O; x|=(x>>d)&O; x|=(x>>d)&O; x|=(x>>d)&O; L|=(x>>d)&E;} return L;}
static u64 flips(u64 P,u64 O,u64 m){ u64 f=0; for(int i=0;i<4;i++){int d=DR[i]; u64 x=(m<<d)&O; x|=(x<<d)&O; x|=(x<<d)&O; x|=(x<<d)&O; if((x<<d)&P)f|=x; x=(m>>d)&O; x|=(x>>d)&O; x|=(x>>d)&O; x|=(x>>d)&O; if((x>>d)&P)f|=x;} return f;}
static u64 legal(const S*s){return legalpo(s->p,s->o);}
static inline int sgn(int x){return (x>0)-(x<0);}
static int step(S*s,u64 b,int*res){ u64 f=flips(s->p,s->o,b), P=s->p|b|f, O=s->o&~f; if(legalpo(O,P)){s->p=O;s->o=P;return 0;} if(legalpo(P,O)){s->p=P;s->o=O;return 1;} *res=sgn(PC(P)-PC(O)); return 2;}
static int nega(u64 P,u64 O,int al,int be){ nodes++; u64 L=legalpo(P,O); if(!L){ if(!legalpo(O,P))return sgn(PC(P)-PC(O)); return -nega(O,P,-be,-al);} int em=PC(BRD&~(P|O)); TT*e=0; u64 key=0;
  if(em>4){ key=mix(P,O)|1; e=&tt[key>>(64-TTB)]; if(e->k==key){ if(e->lo>=be)return e->lo; if(e->hi<=al)return e->hi; if(e->lo==e->hi)return e->lo; if(e->lo>al)al=e->lo; if(e->hi<be)be=e->hi; } }
  u64 nP[32],nO[32]; int sc[32],k=0; for(u64 x=L;x;x&=x-1){u64 m=x&-x,f=flips(P,O,m); u64 a=P|m|f,b=O&~f; int q=em>4?PC(legalpo(b,a))*4-((m&0x0042000000004200ULL)?6:0):0; int j=k++; while(j>0&&sc[j-1]>q){sc[j]=sc[j-1];nP[j]=nP[j-1];nO[j]=nO[j-1];j--;} sc[j]=q;nP[j]=a;nO[j]=b;}
  int a0=al,b=-1; for(int i=0;i<k;i++){int v=-nega(nO[i],nP[i],-be,-al); if(v>b)b=v; if(v>al)al=v; if(al>=be||b==1)break;}
  if(e){int lo=-1,hi=1; if(b>=be)lo=b; else if(b<=a0)hi=b; else lo=hi=b; if(b==1)lo=1; if(e->k==key){ if(e->lo>lo)lo=e->lo; if(e->hi<hi)hi=e->hi; } e->k=key; e->lo=lo; e->hi=hi;} return b; }
static int solve(const S*s){return nega(s->p,s->o,-1,1);}
#endif
#define NIN (2*CELLS)
static void sinit(void){tt=calloc(1ull<<TTB,sizeof(TT));}
static int mvals(const S*s,int8_t*v){ int b=-2; memset(v,-9,ACT); for(u64 L=legal(s);L;L&=L-1){u64 m=L&-L; S t=*s; int r,q=step(&t,m,&r); int x=q==2?r:q==1?solve(&t):-solve(&t); v[act_of(CTZ(m))]=x; if(x>b)b=x;} return b;}
// ---- network ----
typedef struct{float a[NIN][HID],ab[HID],b[HID][HID],bb[HID],c[ACT+1][HID],cb[ACT+1];} Net;
#define NP (sizeof(Net)/sizeof(float))
static Net net,g,am,av; static long tstep=0;
typedef struct{int idx[CELLS],n; float h1[HID],h2[HID],o[ACT+1],p[ACT],v; uint8_t leg[ACT];} Fw;
static void fwd(const S*s,Fw*f){ f->n=0; for(int i=0;i<CELLS;i++){u64 b=1ull<<cellof(i); if(s->p&b)f->idx[f->n++]=i; else if(s->o&b)f->idx[f->n++]=i+CELLS;}
  float*h=f->h1; memcpy(h,net.ab,sizeof(net.ab)); for(int k=0;k<f->n;k++){float*w=net.a[f->idx[k]]; for(int j=0;j<HID;j++)h[j]+=w[j];} for(int j=0;j<HID;j++)h[j]=h[j]>0?h[j]:0;
  { float*o2=f->h2; memcpy(o2,net.bb,sizeof(net.bb)); int kk[HID],m=0; for(int k=0;k<HID;k++)if(h[k]>0)kk[m++]=k; int i=0; for(;i+3<m;i+=4){const float*w0=net.b[kk[i]],*w1=net.b[kk[i+1]],*w2=net.b[kk[i+2]],*w3=net.b[kk[i+3]]; float x0=h[kk[i]],x1=h[kk[i+1]],x2=h[kk[i+2]],x3=h[kk[i+3]]; for(int j=0;j<HID;j++)o2[j]+=x0*w0[j]+x1*w1[j]+x2*w2[j]+x3*w3[j];} for(;i<m;i++){const float*w0=net.b[kk[i]]; float x0=h[kk[i]]; for(int j=0;j<HID;j++)o2[j]+=x0*w0[j];} for(int j=0;j<HID;j++)o2[j]=o2[j]>0?o2[j]:0; }
  memset(f->leg,0,sizeof(f->leg)); for(u64 L=legal(s);L;L&=L-1)f->leg[act_of(CTZ(L))]=1;
  float mx=-1e30; for(int j=0;j<=ACT;j++){ if(j<ACT&&!f->leg[j]){f->o[j]=0;continue;} float q=net.cb[j]; {const float*w=net.c[j]; float ac[16]={0}; for(int k=0;k<HID;k+=16)for(int t=0;t<16;t++)ac[t]+=w[k+t]*f->h2[k+t]; for(int t=0;t<16;t++)q+=ac[t];} f->o[j]=q; if(j<ACT&&q>mx)mx=q;}
  float z=0; for(int c=0;c<ACT;c++){f->p[c]=f->leg[c]?expf(f->o[c]-mx):0; z+=f->p[c];} for(int c=0;c<ACT;c++)f->p[c]/=z; f->v=tanhf(f->o[ACT]);}
static void bwd(Fw*f,float*go){ float d2[HID]={0},d1[HID]={0}; for(int j=0;j<=ACT;j++){float q=go[j]; if(q==0)continue; g.cb[j]+=q; for(int k=0;k<HID;k++){g.c[j][k]+=q*f->h2[k]; d2[k]+=q*net.c[j][k];}}
  for(int j=0;j<HID;j++){ if(f->h2[j]<=0)d2[j]=0; g.bb[j]+=d2[j]; } for(int k=0;k<HID;k++){ float x=f->h1[k]; if(x<=0)continue; float*gw=g.b[k]; const float*w=net.b[k]; float ac[16]={0}; for(int j=0;j<HID;j+=16)for(int t=0;t<16;t++){ gw[j+t]+=x*d2[j+t]; ac[t]+=d2[j+t]*w[j+t]; } float s=0; for(int t=0;t<16;t++)s+=ac[t]; d1[k]=s; }
  for(int k=0;k<HID;k++) if(f->h1[k]<=0)d1[k]=0; for(int k=0;k<HID;k++)g.ab[k]+=d1[k]; for(int i=0;i<f->n;i++){float*w=g.a[f->idx[i]]; for(int k=0;k<HID;k++)w[k]+=d1[k];}}
static void adam(float lr,float sc){ tstep++; float*p=(float*)&net,*q=(float*)&g,*m=(float*)&am,*v=(float*)&av; double nn=0; for(size_t i=0;i<NP;i++){q[i]*=sc; nn+=q[i]*q[i];} float cl=nn>0.25?0.5/sqrt(nn):1;
  float c1=1-powf(0.9f,tstep),c2=1-powf(0.999f,tstep); for(size_t i=0;i<NP;i++){float x=q[i]*cl; m[i]=.9f*m[i]+.1f*x; v[i]=.999f*v[i]+.001f*x*x; p[i]-=lr*(m[i]/c1)/(sqrtf(v[i]/c2)+1e-5f);} memset(&g,0,sizeof(g));}
static void init(void){ memset(&net,0,sizeof(net)); float s1=sqrt(2.0/10)*0.6,s2=sqrt(2.0/HID); for(int i=0;i<NIN;i++)for(int j=0;j<HID;j++)net.a[i][j]=s1*rnorm(); for(int i=0;i<HID;i++)for(int j=0;j<HID;j++)net.b[i][j]=s2*rnorm(); for(int i=0;i<=ACT;i++)for(int j=0;j<HID;j++)net.c[i][j]=0.01f*rnorm();}
static int samp(float*p){double u=ru(),s=0; int l=-1; for(int c=0;c<ACT;c++)if(p[c]>0){l=c; s+=p[c]; if(u<s)return c;} return l;}
static int amax(const float*p){int b=0; for(int c=1;c<ACT;c++)if(p[c]>p[b])b=c; return b;}
static u64 rmove(u64 L){int k=(int)(ru()*PC(L)); while(k--)L&=L-1; return L&-L;}
// ---- search ----
typedef struct{S s; int nc,a[24],ch[24]; int8_t sm[24]; float N[24],Q[24],P[24];} Nd; static Nd nd[2002];
static int FLAT=0,FPU=0,WINCHK=0; static float TEMP=1,CP=1.5f,NOISE=0;
static void mk(int i,const S*s,float*v){Fw f; fwd(s,&f); Nd*d=&nd[i]; d->s=*s; d->nc=0; float z=0; for(int c=0;c<ACT;c++)if(f.leg[c]){int k=d->nc++; d->a[k]=c; d->ch[k]=-1; d->N[k]=d->Q[k]=0; d->P[k]=FLAT?1:TEMP==1?f.p[c]:powf(f.p[c]+1e-30f,1/TEMP); z+=d->P[k];} for(int k=0;k<d->nc;k++)d->P[k]/=z; *v=f.v;}
typedef struct{int mv; float gap,share,root;} Tv;
static void search(const S*s,int sims,const int*marks,int nm,int aim,Tv*out){ float v; int cntn=1; mk(0,s,&v); int mi=0; if(NOISE>0){float d[24],z=0; for(int c=0;c<nd[0].nc;c++){d[c]=-logf(ru()+1e-12); z+=d[c];} for(int c=0;c<nd[0].nc;c++)nd[0].P[c]=(1-NOISE)*nd[0].P[c]+NOISE*d[c]/z;}
  for(int t=1;t<=sims;t++){ int path[64],act[64],sm[64],d=0,x=0; float val; while(1){ Nd*q=&nd[x]; float tot=1; for(int c=0;c<q->nc;c++)tot+=q->N[c]; float st=sqrtf(tot),bs=-1e9,fp=0; if(FPU&&tot>1){float w=0; for(int c=0;c<q->nc;c++)w+=q->Q[c]; fp=w/(tot-1);} int b=0; for(int c=0;c<q->nc;c++){float u=(q->N[c]?q->Q[c]/q->N[c]:fp)+CP*q->P[c]*st/(1+q->N[c]); if(u>bs){bs=u;b=c;}}
      path[d]=x; act[d]=b; sm[d]=0; d++; if(q->ch[b]>=0){sm[d-1]=q->sm[b]; x=q->ch[b]; continue;}
      S n=q->s; int r,k=step(&n,bit_of(legal(&q->s),q->a[b]),&r); if(k==2){val=r;break;}
#if GAME==1
      if(WINCHK&&(wins_of(n.p,n.p|n.o)&legal(&n))){val=-1;break;}
#endif
      float vv; mk(cntn,&n,&vv); q=&nd[x]; q->ch[b]=cntn++; q->sm[b]=k; val=k?vv:-vv; break; }
    for(int i=d-1;i>=0;i--){nd[path[i]].N[act[i]]++; nd[path[i]].Q[act[i]]+=val; if(i>0&&!sm[i-1])val=-val;}
    if(mi<nm&&t==marks[mi]){ Nd*q=&nd[0]; int b=0,ai=-1; float mx=-9,sq=0; for(int c=0;c<q->nc;c++){ if(q->N[c]>q->N[b])b=c; if(q->N[c]>0&&q->Q[c]/q->N[c]>mx)mx=q->Q[c]/q->N[c]; sq+=q->Q[c]; if(q->a[c]==aim)ai=c;} out[mi].mv=q->a[b]; out[mi].gap=ai>=0&&q->N[ai]>0?mx-q->Q[ai]/q->N[ai]:2; out[mi].share=ai>=0?q->N[ai]/t:0; out[mi].root=sq/t; mi++; } } }
// ---- training: every game starts with 0..ro random moves ----
static int opening(S*s,int ro){ while(1){ *s=start(); int k=ro?(int)(ru()*(ro+1)):0,pl=0,ok=1; while(k--){int r,q=step(s,rmove(legal(s)),&r); if(q==2){ok=0;break;} if(q==0)pl^=1;} if(ok)return pl; } }
typedef struct{S s; int a,pl; float lp,v,ret,adv; float pi[ACT];} Tr;
static void ppo(long total,float ent,int ro){ int cap=4096+CELLS+8; Tr*bf=malloc(cap*sizeof(Tr)); int*ord=malloc(cap*sizeof(int)); long tr=0;
  while(tr<total){ int n=0; while(n<4096){ S s; int pl=opening(&s,ro),st=n; float R0; while(1){ Fw f; fwd(&s,&f); int a=samp(f.p); bf[n].s=s;bf[n].a=a;bf[n].pl=pl;bf[n].lp=logf(f.p[a]);bf[n].v=f.v; n++; int r,q=step(&s,bit_of(legal(&s),a),&r); if(q==2){R0=pl?-r:r;break;} if(q==0)pl^=1; } for(int i=st;i<n;i++)bf[i].ret=bf[i].pl?-R0:R0; }
    tr+=n; double mu=0,sd=0; for(int i=0;i<n;i++){bf[i].adv=bf[i].ret-bf[i].v; mu+=bf[i].adv;} mu/=n; for(int i=0;i<n;i++)sd+=(bf[i].adv-mu)*(bf[i].adv-mu); sd=sqrt(sd/n)+1e-6; for(int i=0;i<n;i++)bf[i].adv=(bf[i].adv-mu)/sd; float lr=1e-3f*(1-0.9f*tr/total); if(lr<1e-4f)lr=1e-4f;
    for(int ep=0;ep<4;ep++){ for(int i=0;i<n;i++)ord[i]=i; for(int i=n-1;i>0;i--){int j=rn()%(i+1),t=ord[i];ord[i]=ord[j];ord[j]=t;} for(int s=0;s+256<=n;s+=256){ for(int q=s;q<s+256;q++){Tr*t=&bf[ord[q]]; Fw f; fwd(&t->s,&f); float lp=logf(f.p[t->a]+1e-12f),r=expf(lp-t->lp),go[ACT+1]={0}; float dl=((t->adv>0&&r>1.2f)||(t->adv<0&&r<0.8f))?0:-t->adv*r; float E=0; for(int c=0;c<ACT;c++)if(f.p[c]>1e-12f)E-=f.p[c]*logf(f.p[c]); for(int c=0;c<ACT;c++)if(f.leg[c])go[c]=dl*((c==t->a)-f.p[c])+ent*f.p[c]*(logf(f.p[c]+1e-12f)+E); go[ACT]=0.5f*(f.v-t->ret)*(1-f.v*f.v); bwd(&f,go);} adam(lr,1.0f/256);} } } }
static void az(long total,int sims,int ro){ int cap=200000; Tr*bf=malloc((size_t)(cap+64)*sizeof(Tr)); long tr=0; int sz=0,w=0; NOISE=0.25f; Tv tv;
  while(tr<total){ int got=0; while(got<2048){ S s; int pl=opening(&s,ro),k=0; Tr g1[CELLS+2]; float R0; while(1){ search(&s,sims,NULL,0,-1,&tv); float p[ACT]={0}; for(int c=0;c<nd[0].nc;c++)p[nd[0].a[c]]=nd[0].N[c]/sims; g1[k].s=s;g1[k].pl=pl; memcpy(g1[k].pi,p,sizeof(p)); int a=k<12?samp(p):amax(p); k++; int r,q=step(&s,bit_of(legal(&s),a),&r); if(q==2){R0=pl?-r:r;break;} if(q==0)pl^=1; }
        for(int i=0;i<k;i++){g1[i].ret=g1[i].pl?-R0:R0; bf[w]=g1[i]; w=(w+1)%cap; if(sz<cap)sz++;} got+=k; }
    tr+=got; float lr=1e-3f*(1-0.9f*tr/total); if(lr<1e-4f)lr=1e-4f; int st=got*4/256; if(sz<4096)continue; for(int s=0;s<st;s++){ for(int q=0;q<256;q++){Tr*t=&bf[rn()%sz]; Fw f; fwd(&t->s,&f); float go[ACT+1]={0}; for(int c=0;c<ACT;c++)if(f.leg[c])go[c]=f.p[c]-t->pi[c]; go[ACT]=(f.v-t->ret)*(1-f.v*f.v); bwd(&f,go);} adam(lr,1.0f/256);} } NOISE=0; }
static void save(const char*f){FILE*h=fopen(f,"wb"); fwrite(&net,sizeof(net),1,h); fclose(h);} static void load(const char*f){FILE*h=fopen(f,"rb"); if(!h||fread(&net,sizeof(net),1,h)!=1){fprintf(stderr,"no net %s\n",f);exit(2);} fclose(h);}
// ---- position sets ----
typedef struct{S s; int n,nopt,nleg,best; int8_t v[40];} Ps;
static u64*hs; static u64 hn; static int fresh(u64 k){u64 i=k%hn; while(hs[i]){if(hs[i]==k)return 0; i=(i+1)%hn;} hs[i]=k; return 1;}
static Ps*rset(const char*f,int*n){FILE*h=fopen(f,"rb"); if(!h){perror(f);exit(3);} fseek(h,0,SEEK_END); *n=ftell(h)/sizeof(Ps); rewind(h); Ps*q=malloc((*n+1)*sizeof(Ps)); if(fread(q,sizeof(Ps),*n,h)!=(size_t)*n)exit(3); fclose(h); return q;}
static float topp(const S*s,double iT,int*am){Fw f; fwd(s,&f); if(am)*am=amax(f.p); double z=0,mx=0; for(int c=0;c<ACT;c++)if(f.leg[c]){double q=pow(f.p[c]+1e-30,iT); z+=q; if(q>mx)mx=q;} return mx/z;}
int main(int ac,char**a){ ginit(); if(getenv("CPUCT"))CP=atof(getenv("CPUCT")); if(getenv("FPU"))FPU=atoi(getenv("FPU")); if(getenv("WINCHK"))WINCHK=atoi(getenv("WINCHK")); if(getenv("PTEMP"))TEMP=atof(getenv("PTEMP"));
  if(!strcmp(a[1],"train")){ // train p|z seed moves param ro out
    seedr(atoi(a[3])+(a[2][0]=='z'?100000:0)); init(); if(a[2][0]=='z')az(atol(a[4]),atoi(a[5]),atoi(a[6])); else ppo(atol(a[4]),atof(a[5]),atoi(a[6])); save(a[7]); return 0; }
  if(!strcmp(a[1],"gen")){ // gen out seed N lo hi [net ro] : non-trivial positions with lo..hi stones
    sinit(); seedr(atoi(a[3])); int N=atoi(a[4]),lo=atoi(a[5]),hi=atoi(a[6]),k=0; int pol=ac>7,ro=pol?atoi(a[8]):0; if(pol)load(a[7]); hn=8ull*N+1009; hs=calloc(hn,8); FILE*h=fopen(a[2],"wb"); long tries=0;
    while(k<N&&tries++<200L*N){ int stop=lo+(int)(ru()*(hi-lo+1)); S s; if(pol)opening(&s,ro); else s=start(); int r,q=0; while(q!=2&&cnt(&s)<stop){ u64 L=legal(&s); if(pol){Fw f; fwd(&s,&f); q=step(&s,bit_of(L,samp(f.p)),&r);} else q=step(&s,rmove(L),&r);} if(q==2||cnt(&s)!=stop||PC(legal(&s))<2)continue; if(!fresh(mix(s.p,s.o)|1))continue;
      Ps p; memset(&p,0,sizeof(p)); p.s=s; p.n=cnt(&s); p.best=mvals(&s,p.v); for(int c=0;c<ACT;c++)if(p.v[c]>-9){p.nleg++; p.nopt+=p.v[c]==p.best;} if(p.nopt==p.nleg)continue; fwrite(&p,sizeof(p),1,h); k++; } fclose(h); printf("%d positions, %ld tries, %.1fM nodes\n",k,tries,nodes/1e6); return 0; }
  if(!strcmp(a[1],"txt")){ int n; Ps*p=rset(a[2],&n); for(int i=0;i<n;i++){printf("%llu,%llu",(unsigned long long)p[i].s.p,(unsigned long long)p[i].s.o); for(int c=0;c<ACT;c++)printf(",%d",p[i].v[c]); printf("\n");} return 0; }
  if(!strcmp(a[1],"conf")){ load(a[2]); int n; Ps*p=rset(a[3],&n); double ok=0,cf=0,ch=0; for(int i=0;i<n;i++){int b; cf+=topp(&p[i].s,1,&b); ok+=p[i].v[b]==p[i].best; ch+=(double)p[i].nopt/p[i].nleg;} printf("%.4f %.4f %.4f %d\n",ok/n,cf/n,ch/n,n); return 0; }

  if(!strcmp(a[1],"dump")){ // dump net set out nmax sims1 [sims2]: agent move, probabilities, and for each budget the visits and mean values of every move
    load(a[2]); int M; Ps*p=rset(a[3],&M); int nm=atoi(a[5]); if(nm<M)M=nm; int mk_[2]={atoi(a[6]),ac>7?atoi(a[7]):0},K=ac>7?2:1; FILE*h=fopen(a[4],"wb"); Tv o[2]; float P0[ACT],row[2*ACT];
    for(int i=0;i<M;i++){ Fw f; fwd(&p[i].s,&f); memcpy(P0,f.p,sizeof(P0)); fwrite(P0,4,ACT,h); for(int k=0;k<K;k++){ search(&p[i].s,mk_[k],mk_+k,1,-1,o+k); memset(row,0,sizeof(row)); for(int c=0;c<nd[0].nc;c++){row[nd[0].a[c]]=nd[0].N[c]; row[ACT+nd[0].a[c]]=nd[0].N[c]>0?nd[0].Q[c]/nd[0].N[c]:-9;} fwrite(row,4,2*ACT,h);} } fclose(h); return 0; }

  if(!strcmp(a[1],"match")){ // match netA netB openings seed ro : every opening is played twice with sides swapped, both sides play their top move without search
    static Net A,B; load(a[2]); A=net; load(a[3]); B=net; int G=atoi(a[4]); seedr(atoi(a[5])); int ro=atoi(a[6]); double w=0,d=0,l=0; for(int q=0;q<G;q++){ S s0; opening(&s0,ro); for(int sd=0;sd<2;sd++){ S s=s0; int t=sd,r=0,k; while(1){ memcpy(&net,t?&B:&A,sizeof(net)); Fw f; fwd(&s,&f); k=step(&s,bit_of(legal(&s),amax(f.p)),&r); if(k==2)break; if(k==0)t^=1; } int ra=t?-r:r; if(ra>0)w++; else if(ra<0)l++; else d++; } } printf("%.0f %.0f %.0f\n",w,d,l); return 0; }

  if(!strcmp(a[1],"force")){ // force net set out sims : every legal move gets a search of its own; its value for the side that moves
    load(a[2]); int M; Ps*p=rset(a[3],&M); int sims=atoi(a[5]); FILE*h=fopen(a[4],"wb"); float row[ACT]; Tv o; int mk1[1]={sims};
    for(int i=0;i<M;i++){ for(int c=0;c<ACT;c++)row[c]=-9; for(u64 L=legal(&p[i].s);L;L&=L-1){ u64 b=L&-L; int c=act_of(CTZ(L)),r; S s=p[i].s; int k=step(&s,b,&r); if(k==2)row[c]=r; else { search(&s,sims,mk1,1,-1,&o); row[c]=k?o.root:-o.root; } } fwrite(row,4,ACT,h); } fclose(h); return 0; }
  if(!strcmp(a[1],"dumpT")){ // dumpT net set out sims level... : prior rescaled so that the mean top probability over the set equals each level, then visits and mean values of every move
    load(a[2]); int M; Ps*p=rset(a[3],&M); int sims=atoi(a[5]),nl=ac-6,b_; Tv o; int mk1[1]={sims}; float row[2*ACT]; FILE*h=fopen(a[4],"wb");
    for(int l=0;l<nl;l++){ double target=atof(a[6+l]),lo=log(0.02),hi=log(60); int st=M>4000?M/4000:1; for(int it=0;it<36;it++){double t=(lo+hi)/2,m=0; int c=0; for(int i=0;i<M;i+=st,c++)m+=topp(&p[i].s,exp(-t),0); if(m/c>target)lo=t; else hi=t;}
      TEMP=exp((lo+hi)/2); for(int i=0;i<M;i++){ search(&p[i].s,sims,mk1,1,-1,&o); memset(row,0,sizeof(row)); for(int c=0;c<nd[0].nc;c++){row[nd[0].a[c]]=nd[0].N[c]; row[ACT+nd[0].a[c]]=nd[0].N[c]>0?nd[0].Q[c]/nd[0].N[c]:-9;} fwrite(row,4,2*ACT,h);} TEMP=1; } fclose(h); return 0; }
  // eval net set out level1 level2 ... : own prior and equal prior at 100 and 1000 simulations, then prior sharpened/softened to each mean level at 100
  load(a[2]); int M; Ps*p=rset(a[3],&M); int nl=ac-5; int*am=malloc(M*sizeof(int)); float*cf=malloc(M*sizeof(float)); for(int i=0;i<M;i++)cf[i]=topp(&p[i].s,1,am+i);
  float Tm[16]; for(int l=0;l<nl;l++){double target=atof(a[5+l]),lo=log(0.02),hi=log(60); int st=M>4000?M/4000:1; for(int it=0;it<36;it++){double t=(lo+hi)/2,m=0; int c=0; for(int i=0;i<M;i+=st,c++)m+=topp(&p[i].s,exp(-t),0); if(m/c>target)lo=t; else hi=t;} Tm[l]=exp((lo+hi)/2);}
  FILE*h=fopen(a[4],"w"); fprintf(h,"n,nopt,nleg,conf,ok"); const char*nm[4]={"own","own1k","eq","eq1k"}; for(int k=0;k<4;k++)fprintf(h,",s_%s,k_%s,g_%s,h_%s,r_%s",nm[k],nm[k],nm[k],nm[k],nm[k]); for(int l=0;l<nl;l++)fprintf(h,",s_L%d,k_L%d,T_L%d",l,l,l); fprintf(h,"\n");
  int marks[2]={100,1000}; for(int i=0;i<M;i++){ Ps*q=p+i; fprintf(h,"%d,%d,%d,%.7f,%d",q->n,q->nopt,q->nleg,cf[i],q->v[am[i]]==q->best); Tv o[2]; for(int fl=0;fl<2;fl++){FLAT=fl;TEMP=1; search(&q->s,1000,marks,2,am[i],o); for(int k=0;k<2;k++)fprintf(h,",%d,%d,%.4f,%.4f,%.4f",o[k].mv==am[i],q->v[o[k].mv]==q->best,o[k].gap,o[k].share,o[k].root);} FLAT=0; for(int l=0;l<nl;l++){TEMP=Tm[l]; search(&q->s,100,marks,1,am[i],o); fprintf(h,",%d,%d,%.4f",o[0].mv==am[i],q->v[o[0].mv]==q->best,Tm[l]);} TEMP=1; fprintf(h,"\n"); } fclose(h); return 0; }
