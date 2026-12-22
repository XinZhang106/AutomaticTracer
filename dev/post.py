"""radius measurement + consolidation of parallel paths (prototype)"""
import os,sys
import sys,numpy as np; from numba import njit; from scipy import ndimage as ndi; from scipy.spatial import cKDTree
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); sys.dont_write_bytecode=True
import adaptive_engine as E
def direction(par,um,span=2.5):
    """local xy direction: from ~span um upstream"""
    n=len(par); st=E._steps(par,um); up=np.arange(n)
    @njit
    def walk(par,st,span):
        n=len(par); o=np.arange(n)
        for i in range(n):
            u=i;s=0.
            while par[u]>=0 and s<span: s+=st[u]; u=par[u]
            o[i]=u
        return o
    a=walk(par,st,span); d=um[:,:2]-um[a][:,:2]; l=np.linalg.norm(d,axis=1); 
    # nodes at the start: use the child's direction
    for i in range(n-1,-1,-1):
        if l[i]<1.0 and par[i]>=0 and False: pass
    d[l<.3]=[1,0]; l=np.maximum(np.linalg.norm(d,axis=1),1e-6); return d/l[:,None]
def halfwidth(sm,um,d,sp,rmax=6.0,step=0.1):
    """half width at half maximum of the profile across the process, in the image plane; sp=(z,y,x)"""
    t=np.arange(-rmax,rmax+step/2,step); nrm=np.c_[-d[:,1],d[:,0]]; n=len(um); out=np.zeros(n); pk=np.zeros(n); bgv=np.zeros(n); off=np.zeros(n); c=len(t)//2
    for a in range(0,n,20000):
        u=um[a:a+20000]; m=nrm[a:a+20000]; dd=d[a:a+20000]; P=0
        for s in (-.6,0,.6):
            x=(u[:,0:1]+m[:,0:1]*t+dd[:,0:1]*s)/sp[2]; y=(u[:,1:2]+m[:,1:2]*t+dd[:,1:2]*s)/sp[1]; z=np.repeat(u[:,2:3]/sp[0],len(t),1); P=P+ndi.map_coordinates(sm,[z,y,x],order=1,mode='nearest')/3
        w=int(1.0/step); j=c-w+np.argmax(P[:,c-w:c+w+1],1); r=np.arange(len(u)); p=P[r,j]
        bg=np.minimum(np.percentile(P[:,:c],20,axis=1),np.percentile(P[:,c+1:],20,axis=1)); bg=np.minimum(bg,p); h=bg+.5*(p-bg); below=P<h[:,None]
        ix=np.arange(len(t)); R=np.where(below&(ix[None]>j[:,None]),ix[None],10**6).min(1); L=np.where(below&(ix[None]<j[:,None]),ix[None],-10**6).max(1)
        def edge(k,sg):
            ok=np.abs(k)<10**5; kk=np.clip(k,1,len(t)-2); a0=P[r,kk]; a1=P[r,kk-sg]; f=np.where(ok,np.clip((h-a0)/np.maximum(a1-a0,1e-9),0,1),0); return np.where(ok,(np.abs(k-j)-f)*step,np.inf)
        out[a:a+20000]=np.minimum(edge(R,1),edge(L,-1)); pk[a:a+20000]=p; bgv[a:a+20000]=bg; off[a:a+20000]=t[j]
    return np.minimum(out,rmax),pk,bgv,off
def smooth(par,v,it=6):
    n=len(par); k=par>=0; v=v.astype(float).copy()
    for _ in range(it):
        s=v.copy(); c=np.ones(n); s[k]+=v[par[k]]; c[k]+=1; np.add.at(s,par[k],v[k]); np.add.at(c,par[k],1); v=s/c
    return v
@njit(cache=True)
def _longest(par,st,keep):
    n=len(par); H=np.zeros(n); best=np.full(n,-1,np.int32); start=np.zeros(n,np.bool_)
    for i in range(n-1,-1,-1):
        q=par[i]
        if keep[i] and q>=0 and H[i]+st[i]>H[q]: H[q]=H[i]+st[i]; best[q]=i
    for i in range(n):
        if keep[i] and par[i]>=0 and (best[par[i]]!=i or par[par[i]]<0): start[i]=True
    return H,best,start
def consolidate(par,um,keep,r,smin=5.,pad=.6,kxy=1.0,kz=1.6,zmin=2.0,tail=3.0):
    """Accept branches longest first. The part of a branch that runs inside an already accepted process is not a branch:
    it is dropped and the rest is re-attached to that process. Returns new parent array (-1 roots, -2 removed)."""
    n=len(par); st=E._steps(par,um); H,best,start=_longest(par,st,keep); new=np.full(n,-2,np.int64); new[par<0]=-1
    roots=np.where(par<0)[0]; g=2.0; grid={}
    def add(i):
        k=(int(um[i,0]//g),int(um[i,1]//g)); grid.setdefault(k,[]).append(i)
    acc=np.zeros(n,bool); acc[roots]=True
    for i in roots: add(i)
    def inside(i,own):
        kx,ky=int(um[i,0]//g),int(um[i,1]//g); b=-1; bd=1e9
        for a in range(-3,4):
            for c in range(-3,4):
                for j in grid.get((kx+a,ky+c),()):
                    dx=um[i,0]-um[j,0]; dy=um[i,1]-um[j,1]; dz=abs(um[i,2]-um[j,2]); R=max(1.0,kxy*r[j]+pad); Z=max(zmin,kz*r[j]+pad)
                    q=(dx*dx+dy*dy)/(R*R)+(dz/Z)**2
                    if q<=1 and q<bd: bd=q; b=j
        return b
    order=np.where(start)[0]; order=order[np.argsort(-(H[order]+st[order]))]
    for s in order:
        seq=[s]
        while best[seq[-1]]>=0: seq.append(best[seq[-1]])
        hit=[inside(i,None) for i in seq]; 
        # leading part inside something accepted -> re-attach at the last such node
        # (allow short gaps); trailing part inside -> trim
        d=np.array([st[i] for i in seq]); free=np.array([h<0 for h in hit]); 
        if not free.any(): 
            for i,h in zip(seq,hit): alias[i]=h
            continue
        a=int(np.argmax(free)); last=0
        run=0.; k=a
        # skip isolated short free stretches (<1.5 um) before a long inside stretch
        while True:
            e=a
            while e<len(seq) and free[e]: e+=1
            if e<len(seq) and d[a:e].sum()<1.5:
                nx=e
                while nx<len(seq) and not free[nx]: nx+=1
                if nx>=len(seq): a=len(seq); break
                a=nx; continue
            break
        z=len(seq)
        while z>a and not free[z-1]: z-=1
        for i,h in zip(seq[:a],hit[:a]):
            if h>=0: alias[i]=h
        for i,h in zip(seq[z:],hit[z:]): alias[i]=h
        if a>=z: continue
        if a>0:
            att=hit[a-1] if hit[a-1]>=0 else inside(seq[a-1],None)
            if att<0: att=alias.get(par[seq[a]],-1)
        else:
            att=par[seq[0]]
        t=0
        while att>=0 and not acc[att] and t<50: att=alias.get(att,-1); t+=1
        if att<0 or not acc[att]:
            nb=inside(seq[a],None); 
            if nb<0: continue
            att=nb
        if d[a:z].sum()<smin and False: continue
        new[seq[a]]=att
        for i,j in zip(seq[a+1:z],seq[a:z-1]): new[i]=j
        for i in seq[a:z]: acc[i]=True; add(i)
    return new
alias={}
def order_nodes(new,um):
    """compact arrays, parents first"""
    k=np.where(new>-2)[0]; ch={}
    for i in k:
        if new[i]>=0: ch.setdefault(int(new[i]),[]).append(int(i))
    st=[int(i) for i in k if new[i]==-1]; o=[]
    while st: u=st.pop(); o.append(u); st+=ch.get(u,[])
    ix={u:i for i,u in enumerate(o)}; return np.array(o),np.array([ix[int(new[u])] if new[u]>=0 else -1 for u in o])
