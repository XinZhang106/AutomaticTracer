import os
import sys,json,time,numpy as np; import post; E=post.E
from scipy import ndimage as ndi; from skimage.feature import peak_local_max; from skimage.segmentation import watershed
def grid(sm,sp,g=.8):
    sp=np.array(sp); f=np.minimum(sp/g,1.); f=np.maximum(1,np.round(np.array(sm.shape)*f))/np.array(sm.shape); s=ndi.zoom(ndi.uniform_filter(sm,np.maximum(1,np.round(1/f)).astype(int)),f,order=1); return s,f,sp*np.array(sm.shape)/np.array(s.shape)
def find(sm,sp,rel=.35,rmin=3.,bright=.5,maxn=4):
    s,f,g3=grid(sm,sp); core=ndi.gaussian_filter(s,2.0/g3)       # brightness of thick things only
    ref=float(core.max()); out=[]
    m=ndi.binary_opening(np.pad(s>rel*ref,3,mode='edge'),E._ellipsoid((2.,)*3,g3))[3:-3,3:-3,3:-3]
    ed=ndi.distance_transform_edt(np.pad(m,1,mode='edge'),sampling=g3)[1:-1,1:-1,1:-1]
    # xy distance: soma may be cut by the stack's top or bottom
    pk=peak_local_max(ndi.gaussian_filter(ed,.8),min_distance=max(1,int(4/g3.mean())),threshold_abs=.8*rmin,exclude_border=False,labels=m.astype(int))
    if len(pk)==0: return [],ref
    mk=np.zeros(s.shape,int); mk[tuple(pk.T)]=np.arange(1,len(pk)+1); L=watershed(-ed,mk,mask=m); n=len(pk); R=np.array([0]+[ed[tuple(q)] for q in pk]); root=list(range(n+1))
    def fd(a):
        while root[a]!=a:a=root[a]
        return a
    neck={}
    for ax in range(3):
        a=np.take(L,range(L.shape[ax]-1),ax);b=np.take(L,range(1,L.shape[ax]),ax);e=np.take(ed,range(L.shape[ax]-1),ax);k=(a!=b)&(a>0)&(b>0)
        for i,j,t in zip(a[k],b[k],e[k]): q=(min(i,j),max(i,j)); neck[q]=max(neck.get(q,0),t)
    for (i,j),t in neck.items():
        if t>.78*min(R[i],R[j]): root[fd(i)]=fd(j)
    M=np.array([fd(i) for i in range(n+1)]);L=M[L]
    for i in np.unique(L):
        if i==0: continue
        r=max(R[j] for j in range(1,n+1) if M[j]==i); w=np.argwhere(L==i); c=w.mean(0)*g3; ext=np.ptp(w,axis=0)*g3; b=float(np.median(s[L==i])); vol=len(w)*g3.prod(); edge=((w[:,1]==0)|(w[:,1]==s.shape[1]-1)|(w[:,2]==0)|(w[:,2]==s.shape[2]-1)).any()
        cv=np.cov((w*g3).T)+np.eye(3)*.1; ev=np.sqrt(np.linalg.eigvalsh(cv)); 
        out.append(dict(xyz=c[::-1].round(1).tolist(),r=float(r),rel=b/ref,vol=float(vol),ext=ext[::-1].round().tolist(),edge=bool(edge),elong=float(ev[2]/ev[1]),core=float(core[L==i].max()/ref)))
    return sorted(out,key=lambda o:-o['core']*min(o['r'],6)),ref
if __name__=='__main__':
    from t2 import prep; from common import *; from concurrent.futures import ProcessPoolExecutor
    global f
    def f(c):
        p,q,sp,im,st,d=prep(c); s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[1/s3[0],.45/s3[1],.45/s3[2]]); o,ref=find(sm,s3); rt=p[int(np.argmin(d))]; return c,rt,o
    S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; cs=S['tune']+S['rtune']
    with ProcessPoolExecutor(2) as ex:
        for c,rt,o in ex.map(f,cs):
            D=[float(np.linalg.norm(np.array(x['xyz'])-rt)) for x in o]; j=int(np.argmin(D)) if D else -1
            print(c,'Q%.2f'%Q[c],'n',len(o),'nearest rank',j,'dist %.0f'%(D[j] if D else 99),'|',' ; '.join('d%.0f r%.1f core%.2f rel%.2f el%.1f v%d%s'%(D[i],x['r'],x['core'],x['rel'],x['elong'],x['vol'],' E' if x['edge'] else '') for i,x in enumerate(o[:5])),flush=True)
