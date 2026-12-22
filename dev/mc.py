import sys,os,numpy as np,cv2; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); sys.dont_write_bytecode=True
import adaptive_engine as E,auto_dendrite as A,e2e; from common import *; from t2 import prep
from scipy import ndimage as ndi
COL=[(90,220,60),(255,140,40),(200,80,255),(0,200,255)]
def starter_for(im,sp,o,p):
    """demo only: primary dendrites of a neighbouring cell = its own candidate branches within 25 um of its soma"""
    s3=p['spacing']; Y,X=im.shape[1:]; c=np.array(o['xyz_um'])/np.array(sp); r=o['r_um']
    line=np.array([[c[0]+t/sp[0],c[1],c[2]] for t in(-1,0,1)]); a=np.arange(0,2*np.pi,.2); shell=np.array([[c[0]+(r+1.5)*np.cos(t)/sp[0],c[1]+(r+1.5)*np.sin(t)/sp[1],c[2]] for t in a]); lim=np.array(im.shape[::-1])-1; shell=np.clip(shell,0,lim)
    q=dict(p); par,C=E.trace_cells(im,[([dict(pts=np.clip(line,0,lim))],[dict(pts=shell)])],[],q,log=lambda *x:None)
    par=par[0]; um=lambda i:np.stack(np.unravel_index(np.array(i),im.shape)[::-1],1)*np.array(sp); sd=set(C['seeds'].tolist()); ch={}
    for k,v in par.items(): ch.setdefault(v,[]).append(k)
    cen=np.array(o['xyz_um']); out=[]; st=[(s,[s]) for s in sd if s in ch]
    keep={k:v for k,v in par.items() if np.linalg.norm(um([k])[0]-cen)<30}
    for att,seq in A.decompose(keep,sd):
        g=um([att]+seq)
        if att in sd and np.linalg.norm(g[-1]-g[0])>12: out.append((g/np.array(sp)).round())
    return np.clip(line,0,lim).round(),out
def go(c):
    p,q,sp,im,st,d=prep(c); P=dict(E.DEFAULTS); P['spacing']=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[1/sp[2],.45/sp[1],.45/sp[0]]); del a
    sv=[E._vox([x for x in st['paths'] if x['swctype']=='1'],im.shape)]; oth=E.find_other_somata(sm,sv,P); del sm; paths=list(st['paths'])
    for o in oth:
        o.pop('mask'); line,dn=starter_for(im,sp,o,P); print(c,'neighbour',[round(v) for v in o['xyz_um']],'primaries',len(dn),flush=True)
        if not dn: continue
        i=len(paths)+1; paths.append(dict(id=str(i),swctype='1',pts=line)); 
        for g in dn: paths.append(dict(id=str(len(paths)+1),swctype='3',pts=g))
    st=dict(st,paths=paths); os.makedirs('e2e/multi',exist_ok=True); sf=f'e2e/multi/{c}_starter.traces'; e2e.write_starter(sf,st); outs=A.run(e2e.fn(c),sf,out=f'e2e/multi/{c}_auto.traces'); outs=[outs] if isinstance(outs,str) else outs
    f=im.astype(np.float32); m=np.clip(f-np.median(f.reshape(len(f),-1),1)[:,None,None],0,None).max(0); g=(255*np.clip(m/np.percentile(m,99.7),0,1)**.45).astype(np.uint8); k=max(1,round(1000/max(g.shape))); g=cv2.resize(g,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC); L=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); R=(L*.5).astype(np.uint8)
    for j,o in enumerate(outs):
        for x in A.read_traces(o)['paths']: cv2.polylines(R,[((x['pts'][:,:2]+.5)*k*8).astype(int).reshape(-1,1,2)],False,COL[j%4],2,cv2.LINE_AA,3)
    # recall of the human-traced cell within its own file
    import h; from scipy.spatial import cKDTree
    e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8)&(d>25); G=h.dens(p[e],p[q[e]]); 
    for o in outs:
        W=np.vstack([h.dens(x['pts'][:-1]*sp,x['pts'][1:]*sp) for x in A.read_traces(o)['paths'][1:]]); al=h.dens(p[q>=0],p[q[q>=0]]); print('  ',os.path.basename(o),'length %.0f um; covers %.2f of the human-traced cell; %.2f of it lies on the human trace'%(len(W)/2,(cKDTree(W).query(G)[0]<=3).mean(),(cKDTree(al).query(W)[0]<=3).mean()),flush=True)
    cv2.imwrite(f'multi_{c}.jpg',np.hstack([L,R]),[cv2.IMWRITE_JPEG_QUALITY,85])
for c in sys.argv[1].split(','): go(c)
