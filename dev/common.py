import re,glob,os,gzip,numpy as np,tifffile
import xml.etree.ElementTree as ET
B='/mnt/user-data/uploads'
RGC={'Confocal':['061919Bc3','070320Ac12','012120Ac11','040419Ac3','062017Bc1','042420Ac6','041619Ac1','012820Ac5','021820Ac2','061617Ac2','061417Bc3','052220Ac28'],
 '2P':['090914Ac9','012219Ac1','033116Ac2','042419Ac24','100915Ac1','073119Bc13','081716Bc2','032615Bc6','083019Ac1','062017Ac4','050818Bc6','081121Ac2']}
WH={c:k for k,v in RGC.items() for c in v}
def swc(c):
    if c in WH: return tr(c)
    f=max(glob.glob(f'{B}/done/{c}/*.swc'),key=os.path.getsize); tx=open(f,errors='replace').read()
    sp=[float(x) for x in re.search(r'Voxel separation.*?: ([\d.]+), ([\d.]+), ([\d.]+)',tx).groups()]
    a=np.array([[float(x) for x in l.split()[:7]] for l in tx.splitlines() if l.strip() and l[0]!='#'])
    ix={int(i):k for k,i in enumerate(a[:,0])}
    return a[:,2:5],np.array([ix.get(int(q),-1) for q in a[:,6]]),a[:,1].astype(int),sp
def tr(c):
    """SNT .traces -> node tree (um). Extra primaries starting <=25 um from the main root are joined to it (no length)."""
    raw=open(f'{B}/{WH[c]}/{c}/{c}.traces','rb').read(); raw=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw
    R=ET.fromstring(raw); s=R.find('samplespacing').attrib; sp=[float(s[k]) for k in 'xyz']
    P=[];Q=[];first={};L={};fit=set(a.get('fitted') for a in R.findall('path'))-{None}
    ps=[e for e in R.findall('path') if e.get('id') not in fit or True]
    fitted_ids={e.get('fitted') for e in ps if e.get('fitted')}; ps=[e for e in ps if e.get('id') not in fitted_ids]
    for e in ps:
        pt=np.array([[float(q.get('x')),float(q.get('y')),float(q.get('z'))] for q in e.findall('point')])*sp
        i0=len(P); first[e.get('id')]=(i0,len(pt)); P+=list(pt); Q+=[-1]+list(range(i0,i0+len(pt)-1)); L[e.get('id')]=e
    P=np.array(P);Q=np.array(Q); r0=None
    prim=[k for k in first if L[k].get('startson') not in first]; main=max(prim,key=lambda k:first[k][1]) if prim else None
    # root = the primary start closest to the other primaries (soma)
    S=np.array([P[first[k][0]] for k in prim]); D=np.linalg.norm(S[:,None]-S[None],axis=2); main=prim[int(np.argmax((D<25).sum(1)))]
    for k,(i,n) in first.items():
        so=L[k].get('startson')
        if so in first:
            a,m=first[so]; seg=P[a:a+m]; Q[i]=a+int(np.argmin(np.linalg.norm(seg-P[i],axis=1)))
        elif k!=main and np.linalg.norm(P[i]-P[first[main][0]])<=25: Q[i]=first[main][0]
    # put main root first
    r=first[main][0]
    return P,Q,np.zeros(len(P),int),sp
def root(c,p,q):
    if c not in WH: return int(np.where(q<0)[0][0])
    rs=np.where(q<0)[0]; n=np.bincount(q[q>=0],minlength=len(q)); 
    best=max(rs,key=lambda r:_size(q,r)); return int(best)
def _size(q,r):
    ch={}
    for i,k in enumerate(q): ch.setdefault(k,[]).append(i)
    st=[r];n=0
    while st: u=st.pop();n+=1;st+=ch.get(u,[])
    return n
def img(c):
    if c in WH: return tifffile.imread(f'{B}/{WH[c]}/{c}/{c}'+('_cell.tif' if WH[c]=='Confocal' else '.tif'))
    return tifffile.imread(f'{B}/done/{c}/{c}_cell.tif')
