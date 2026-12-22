import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
def somata(sm,cells,p,g=0.8,rel=0.35,rmin=3.0):
    """bright compact bodies on a ~0.8 um isotropic grid. returns (own mask, other mask(labelled), info) in full resolution"""
    sp=np.array(p['spacing']); f=np.minimum(sp/g,1.0); sh=np.maximum(1,np.round(np.array(sm.shape)*f)).astype(int); f=sh/np.array(sm.shape)
    s=ndi.zoom(ndi.uniform_filter(sm,np.maximum(1,np.round(1/f)).astype(int)),f,order=1); sh=np.array(s.shape); g3=sp*np.array(sm.shape)/sh
    lines=[]; I=[]
    for c in cells:
        v=np.vstack([e['pts'] for e in c if e['swctype']=='1'])[:,::-1]; w=np.clip(np.round(v*f).astype(int),0,sh-1); lines.append(w); 
        lo=np.maximum(w.min(0)-np.ceil(8/g3).astype(int),0); hi=w.max(0)+np.ceil(8/g3).astype(int)+1; I.append(np.percentile(s[tuple(slice(a,c) for a,c in zip(lo,hi))],99.5))
    m=s>rel*min(I); r=lambda u:[int(np.ceil(u/x)) for x in g3]
    rz,ry,rx=r(2.0); z,y,x=np.ogrid[-rz:rz+1,-ry:ry+1,-rx:rx+1]; ball=(z*g3[0]/2.)**2+(y*g3[1]/2.)**2+(x*g3[2]/2.)**2<=1
    m=ndi.binary_opening(np.pad(m,3,mode='edge'),ball)[3:-3,3:-3,3:-3]; ed=ndi.distance_transform_edt(np.pad(m,1,mode='edge'),sampling=g3)[1:-1,1:-1,1:-1]
    pk=peak_local_max(ndi.gaussian_filter(ed,.8),min_distance=max(1,int(4/g3.mean())),threshold_abs=rmin*.8,exclude_border=False,labels=m.astype(int))
    if len(pk)==0: return None
    mk=np.zeros(s.shape,int); mk[tuple(pk.T)]=np.arange(1,len(pk)+1); L=watershed(-ed,mk,mask=m); n=len(pk); R=np.array([0]+[ed[tuple(q)] for q in pk])
    # merge over-split bodies whose neck is nearly as wide as the smaller body
    par=list(range(n+1))
    def fd(a):
        while par[a]!=a: a=par[a]
        return a
    neck={}
    for ax in range(3):
        a=np.take(L,range(L.shape[ax]-1),ax); b=np.take(L,range(1,L.shape[ax]),ax); e=np.take(ed,range(L.shape[ax]-1),ax); k=(a!=b)&(a>0)&(b>0)
        for i,j,t in zip(a[k],b[k],e[k]): q=(min(i,j),max(i,j)); neck[q]=max(neck.get(q,0),t)
    for (i,j),t in neck.items():
        if t>.78*min(R[i],R[j]): par[fd(i)]=fd(j)
    M=np.array([fd(i) for i in range(n+1)]); L=M[L]
    own=[]
    for w in lines:
        l=L[tuple(w.T)]; l=l[l>0]; 
        if len(l): own.append(np.bincount(l).argmax())
        else: own.append(-1)
    ids=[i for i in np.unique(L) if i>0 and i not in own and max(R[j] for j in range(1,n+1) if M[j]==i)>=rmin]
    med=dict(zip(ids,ndi.median(s,L,ids))) if ids else {}; ids=[i for i in ids if med[i]>=.5*min(I)]
    if len(ids)>4: ids=[]
    return L,f,own,ids,{i:max(R[j] for j in range(1,n+1) if M[j]==i) for i in ids},g3
def upsample(mask,shape,f):
    ix=[np.minimum((np.arange(n)+.5)*k,m-1).astype(int) for n,k,m in zip(shape,f,mask.shape)]; return mask[np.ix_(*ix)]
