"""v0.3 core: ridge feature, competitive geodesic, coverage tracing, piecewise features, tree DP."""
import numpy as np, numba
from numba import njit
from scipy import ndimage as ndi
import v030, v021n as b, multi
D=dict(scales=(0.45,0.9,1.8),zs=1.0,k=5.0,alpha=0.02,amax=0.25,fgmax=0.02,minvox=20,halo_um=2.0,gamma=1.0,cover=(2.0,1.2),piece_um=8.0,soma_r_um=15.0,soma_open_um=2.0)
def ridge(z,s,sp):
    sy,sx=s/sp[1],s/sp[2]; g=lambda o:ndi.gaussian_filter(z,[0,sy,sx],order=[0]+o,truncate=3.0)
    yy=g([2,0]);yy*=sy*sy; xx=g([0,2]);xx*=sx*sx; xy=g([1,1]);xy*=sx*sy
    d=np.sqrt(((yy-xx)/2)**2+xy*xy); d-=(yy+xx)/2; d*=2; return d
@njit(cache=True)
def dijk(cost,dom,sz,sy,sx,seeds,labs):
    Z,Y,X=dom.shape; N=Z*Y*X; idx=np.full(N,-1,np.int32); df=dom.ravel(); n=0
    for i in range(N):
        if df[i]: idx[i]=n; n+=1
    vox=np.empty(n,np.int64); n=0
    for i in range(N):
        if df[i]: vox[n]=i; n+=1
    dist=np.full(n,np.inf,np.float32); par=np.full(n,-2,np.int32); lab=np.zeros(n,np.int8); order=np.empty(n,np.int32); done=np.zeros(n,np.bool_); m=0
    h=[(np.float32(0),np.int32(0))]; h.pop()
    import_heap=0
    for s,l in zip(seeds,labs):
        j=idx[s]
        if j>=0: dist[j]=0; par[j]=-1; lab[j]=l; heappush(h,(np.float32(0),j))
    cf=cost.ravel()
    while h:
        d,u=heappop(h)
        if done[u]: continue
        done[u]=True; order[m]=u; m+=1
        g=vox[u]; z=g//(Y*X); y=(g//X)%Y; x=g%X; cu=cf[g]
        for a in range(-1,2):
            zz=z+a
            if zz<0 or zz>=Z: continue
            for e in range(-1,2):
                yy=y+e
                if yy<0 or yy>=Y: continue
                for f in range(-1,2):
                    xx=x+f
                    if xx<0 or xx>=X: continue
                    j=idx[(zz*Y+yy)*X+xx]
                    if j<0 or done[j]: continue
                    nd=np.float32(d+.5*(cu+cf[vox[j]])*np.sqrt(a*a*sz*sz+e*e*sy*sy+f*f*sx*sx))
                    if nd<dist[j]: dist[j]=nd; par[j]=u; lab[j]=lab[u]; heappush(h,(nd,j))
    return vox,idx,dist,par,lab,order[:m]
from heapq import heappush,heappop
@njit(cache=True)
def cover(vox,idx,par,order,ok,shape,rz,ry,rx):
    """sweep reached voxels far->near; an uncovered fg voxel starts a path back to the tree; paths cover their surroundings"""
    Z,Y,X=shape; n=len(vox); cov=np.zeros(n,np.bool_); keep=np.zeros(n,np.bool_)
    def_off=[]
    for a in range(-rz,rz+1):
        for e in range(-ry,ry+1):
            for f in range(-rx,rx+1):
                if (a/max(rz,.5))**2+(e/max(ry,.5))**2+(f/max(rx,.5))**2<=1.01: def_off.append((a,e,f))
    for i in range(n):
        if par[i]==-1: keep[i]=True
    for t in range(len(order)-1,-1,-1):
        u=order[t]
        if cov[u] or keep[u] or not ok[u]: continue
        w=u
        while w>=0 and not keep[w]:
            keep[w]=True; g=vox[w]; z=g//(Y*X); y=(g//X)%Y; x=g%X
            for a,e,f in def_off:
                zz=z+a;yy=y+e;xx=x+f
                if zz<0 or yy<0 or xx<0 or zz>=Z or yy>=Y or xx>=X: continue
                j=idx[(zz*Y+yy)*X+xx]
                if j>=0: cov[j]=True
            w=par[w]
    return keep
def somamask(im_sm,soma,p):
    """soma body from a robust soma-relative threshold; opened to drop dendrite stems"""
    sp=p['spacing']; shape=im_sm.shape; pts=[q['pts'] for q in soma]; cap=np.zeros(shape,bool)
    v=np.round(np.vstack(pts)[:,::-1]).astype(int); r=[int(np.ceil(p['soma_r_um']/s)) for s in sp]
    lo=np.maximum(v.min(0)-r,0); hi=np.minimum(v.max(0)+np.array(r)+1,shape); bb=tuple(slice(a,c) for a,c in zip(lo,hi))
    I=np.median(im_sm[tuple(v.T)]); sub=im_sm[bb]; reach=b.stamp([q-lo[::-1] for q in pts],sub.shape,(p['soma_r_um'],)*3,sp)
    body=ndi.binary_opening((sub>0.35*I)&reach,b.ellipsoid((p['soma_open_um'],)*3,sp)); lb,_=ndi.label(body); w=v-lo; ids=np.unique(lb[tuple(w.T)]); ids=ids[ids>0]
    c=np.isin(lb,ids); c[tuple(w.T)]=True; cap[bb]=b.dilate_box(c,(1.0,)*3,sp); return cap
def candidates(im,cells,p):
    """cells: list of starters (path dicts). Returns the generous candidate forest and node features."""
    sp=p['spacing']; q=dict(p); q['sigma_um']=0; q['bg_um']=0; a=v030.pre(im,q)
    z=ndi.gaussian_filter1d(a,p['zs']/sp[0],axis=0); R1,R2,R3=[ridge(z,s,sp) for s in p['scales']]; R=np.maximum(R1,R2)
    sm=ndi.gaussian_filter(z,[0,.45/sp[1],.45/sp[2]]); del z,a
    seeds=[];labs=[]; cap=np.zeros(im.shape,bool); Y,X=im.shape[1:]
    for l,c in enumerate(cells):
        d=np.vstack([e['pts'] for e in c if e['swctype'] not in('1','2')]); v=np.unique(np.round(d[:,::-1]).astype(int),axis=0)
        seeds.append((v[:,0]*Y+v[:,1])*X+v[:,2]); labs.append(np.full(len(v),l+1)); cap|=somamask(sm,[e for e in c if e['swctype']=='1'],p)
    others=[]
    if p.get('others',True):
        r=multi.somata(sm,cells,p)
        if r is not None:
            Lb,f3,own,ids,rad,g3=r
            for i in ids:
                m=multi.upsample(Lb==i,im.shape,f3); dl=b.dilate_box(m,(1.0,)*3,sp); sh=dl&~m; sh.ravel()[np.concatenate(seeds)]=False; cap|=m
                cc=[float(np.mean(t)*x) for t,x in zip(np.nonzero(Lb==i),g3)]; others.append(dict(z=cc[0],y=cc[1],x=cc[2],r=float(rad[i])))
                e=np.flatnonzero(sh); seeds.append(e); labs.append(np.full(len(e),min(100+len(others),127)))
    seeds=np.concatenate(seeds).astype(np.int64); labs=np.concatenate(labs).astype(np.int8)
    so=seeds[(~cap.ravel()[seeds])&(labs<100)]; so=so if len(so)>20 else seeds[labs<100]; I=float(np.median(ndi.maximum_filter(R,size=(1,3,3)).ravel()[so]))
    s=R.ravel()[::max(1,R.size//2000000)]; nz=s[s!=0]; neg=nz[nz<np.median(nz)] if len(nz) else np.zeros(1); noise=1.4826*float(np.median(np.abs(neg-np.median(nz)))) if len(nz)>.3*len(s) else 0.
    T=max(float(np.quantile(s,1-p['fgmax'])),p['alpha']*I,p['k']*noise)
    fg=R>T; lb,nl=ndi.label(fg,np.ones((3,3,3))); sz=np.bincount(lb.ravel()); sz[0]=0; fg=(sz>=p['minvox'])[lb]; del lb; dom=b.dilate_box(fg,(p['halo_um'],)*3,sp); dom[cap]=False; dom.ravel()[seeds]=True; so2=None
    cost=np.clip(R,0.05*T,None); cost=((cost+T)/cost)**2; cost=cost.astype(np.float32)   # saturating: 1 for bright, 4 at T
    vox,idx,dist,par,lab,order=dijk(cost,dom,sp[0],sp[1],sp[2],seeds,labs); del cost
    tip=b.dilate_box(cap,(3.0,)*3,sp); ok=fg.ravel()[vox]&~tip.ravel()[vox]
    keep=cover(vox,idx,par,order,ok,im.shape,max(1,int(round(p['cover'][0]/sp[0]))),max(1,int(round(p['cover'][1]/sp[1]))),max(1,int(round(p['cover'][1]/sp[2]))))
    keep&=(lab<100); k=order[keep[order]]; new=np.full(len(vox),-1,np.int32); new[k]=np.arange(len(k)); pr=np.where(par[k]>=0,new[par[k]],-1)   # parents precede children
    g=vox[k]; zz,yy,xx=np.unravel_index(g,im.shape); um=np.c_[xx*sp[2],yy*sp[1],zz*sp[0]]
    clut=ndi.gaussian_filter(np.clip(R,0,2*T)[:, ::2, ::2],[2/sp[0],3/sp[1],3/sp[2]]); bg=ndi.gaussian_filter(sm[:, ::2, ::2],[2/sp[0],2.5/sp[1],2.5/sp[2]])
    bs=lambda A:A[zz,np.minimum(yy//2,A.shape[1]-1),np.minimum(xx//2,A.shape[2]-1)]
    eps=.05*T; r=R.ravel()[g]; L=lambda x:np.log(np.clip(x,eps,None))
    F=np.c_[L(r)-np.log(T),L(r)-np.log(I),L(r)-L(bs(clut)),L(sm.ravel()[g])-L(bs(bg)),L(R1.ravel()[g])-L(R2.ravel()[g]),L(R3.ravel()[g])-L(R2.ravel()[g]),L(r)-L(sm.ravel()[g]),dist[k]].astype(np.float32)
    return dict(par=pr,vox=g,um=um,lab=lab[k],F=F,shape=im.shape,T=T,I=I,noise=noise,capsule=cap,others=others,seeds=seeds[labs<100],seedlab=labs,fgfrac=float(fg.mean()))
