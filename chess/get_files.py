# Downloads the chess networks and the endgame tables from their official sources: python3 get_files.py
import urllib.request,json,struct,zlib,os
H=os.path.dirname(os.path.abspath(__file__))+'/'; os.makedirs(H+'syzygy',exist_ok=True); UA={'User-Agent':'python'}
def get(u,o):
    if not os.path.exists(o):
        d=urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=120).read(); open(o,'wb').write(d)
raw='https://raw.githubusercontent.com/'
for r in range(1100,2000,100): get(raw+f'CSSLab/maia-chess/master/maia_weights/maia-{r}.pb.gz',H+f'maia-{r}.pb.gz')
for x in ('policy_index.py','lc0_az_policy_map.py'): get(raw+f'LeelaChessZero/lczero-training/master/tf/{x}',H+'lc_'+x)
for x in json.loads(urllib.request.urlopen(urllib.request.Request('https://api.github.com/repos/niklasf/python-chess/contents/data/syzygy/regular',headers=UA),timeout=60).read()):
    if x['name'].endswith('.rtbw'): get(x['download_url'],H+'syzygy/'+x['name'])
def rng(u,a,b): return urllib.request.urlopen(urllib.request.Request(u,headers={**UA,'Range':f'bytes={a}-{b}'}),timeout=120)
def member(u,name,o):                      # takes one network out of a release archive
    if os.path.exists(o): return
    n=int(rng(u,0,0).headers['Content-Range'].split('/')[1]); d=rng(u,max(0,n-70000),n-1).read(); e=d.rfind(b'PK\x05\x06'); cnt,sz,off=struct.unpack('<HII',d[e+10:e+20]); c=d[off-(n-len(d)):] if off>=n-len(d) else rng(u,off,off+sz).read(); p=0
    for _ in range(cnt):
        h=struct.unpack('<IHHHHHHIIIHHHHHII',c[p:p+46]); nm=c[p+46:p+46+h[10]].decode('latin1')
        if nm==name:
            q=rng(u,h[16],h[16]+29).read(); n1,n2=struct.unpack('<HH',q[26:30]); z=rng(u,h[16]+30+n1+n2,h[16]+30+n1+n2+h[8]-1).read(); open(o,'wb').write(z if h[4]==0 else zlib.decompress(z,-15)); return
        p+=46+h[10]+h[11]+h[12]
    raise SystemExit('not found: '+name)
L='https://github.com/LeelaChessZero/lc0/releases/download/'
for v,f,k in (('v0.24.1','lc0-v0.24.1-windows-cpu-openblas.zip','591226'),('v0.26.3','lc0-v0.26.3-windows-cpu-openblas.zip','703810'),('v0.28.2','lc0-v0.28.2-windows-cpu-openblas.zip','744204'),('v0.28.2','lc0-v0.28.2-windows-gpu-nvidia-cuda.zip','752187')): member(L+v+'/'+f,k+'.pb.gz',H+f'lc0-{k}.pb.gz')
print('done')
