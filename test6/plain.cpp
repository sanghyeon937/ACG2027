
// Plain check of the exact answers: boards as character arrays, every line of play searched to the end of the game, no pruning, results remembered per position.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
static unordered_map<string,int> M; static long nodes=0;
// ---------- Connect Four: rows 0 (bottom) to 5, columns 0 to 6; 'x' the side to move, 'o' the other
static bool four(const string&b,char q){ for(int r=0;r<6;r++)for(int c=0;c<7;c++){ static const int D[4][2]={{0,1},{1,0},{1,1},{1,-1}}; for(auto&d:D){ int k=0; while(k<4){ int y=r+k*d[0],x=c+k*d[1]; if(y<0||y>5||x<0||x>6||b[7*y+x]!=q)break; k++; } if(k==4)return true; } } return false; }
static string swapc(string b){ for(char&c:b)c=c=='x'?'o':c=='o'?'x':c; return b; }
static int c4(const string&b);
static int c4move(const string&b,int c){ int r=0; while(r<6&&b[7*r+c]!='.')r++; if(r==6)return -9; string t=b; t[7*r+c]='x'; if(four(t,'x'))return 1; if(t.find('.')==string::npos)return 0; return -c4(swapc(t)); }
static int c4(const string&b){ auto it=M.find(b); if(it!=M.end())return it->second; nodes++; int best=-2; for(int c=0;c<7;c++){int v=c4move(b,c); if(v>best)best=v;} M[b]=best; return best; }
// ---------- Othello 6x6
static int oth(const string&b);
static bool play(const string&b,int s,string&t){ if(b[s]!='.')return false; t=b; bool any=false; int r=s/6,c=s%6; for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){ if(!dy&&!dx)continue; vector<int> f; int y=r+dy,x=c+dx; while(y>=0&&y<6&&x>=0&&x<6&&b[6*y+x]=='o'){f.push_back(6*y+x);y+=dy;x+=dx;} if(!f.empty()&&y>=0&&y<6&&x>=0&&x<6&&b[6*y+x]=='x'){any=true; for(int k:f)t[k]='x';} } if(any)t[s]='x'; return any; }
static bool can(const string&b){ string t; for(int s=0;s<36;s++)if(play(b,s,t))return true; return false; }
static int score(const string&b){ int d=0; for(char c:b)d+=c=='x'?1:c=='o'?-1:0; return d>0?1:d<0?-1:0; }
static int after(const string&t){ string u=swapc(t); if(can(u))return -oth(u); if(can(t))return oth(t); return score(t); }     // t: the mover's discs are 'x', the other side is to play next
static int oth(const string&b){ auto it=M.find(b); if(it!=M.end())return it->second; nodes++; int best=-2; string t; for(int s=0;s<36;s++)if(play(b,s,t)){int v=after(t); if(v>best)best=v;} M[b]=best; return best; }
int main(int a,char**v){ int g=atoi(v[1]),cells=g==1?42:36,act=g==1?7:36; char line[4096]; long moves=0,bad=0,pos=0; while(fgets(line,sizeof line,stdin)){ string b; vector<int> w; char*p=strtok(line," \n"); b=p; while((p=strtok(0," \n")))w.push_back(atoi(p)); if((int)b.size()!=cells||(int)w.size()!=act){puts("format");return 1;} if(M.size()>6000000)M.clear(); pos++; for(int c=0;c<act;c++){ int x; if(g==1)x=c4move(b,c); else { string t; x=play(b,c,t)?after(t):-9; } if(x!=-9||w[c]!=-9){moves++; bad+=x!=w[c];} } } printf("game %d: %ld positions, %ld legal moves, %ld differ, %ld searched positions\n",g,pos,moves,bad,nodes); }
