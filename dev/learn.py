"""Piecewise branch classifier + tree DP pruning."""
import numpy as np,json,h
from numba import njit
from scipy.spatial import cKDTree
def pieces(par,um,Lmax=8.0):
    """split the forest at forks, and long runs into <=Lmax um pieces. returns piece id per node, piece parent, order parent-first"""
    n=len(par); nc=np.bincount(par[par>=0],minlength=n); st=np.where(par>=0,np.linalg.norm(um-um[par],axis=1),0.)
    return _pc(par,nc,st,Lmax)+(st,nc)
@njit(cache=True)
def _pc(par,nc,st,Lmax):
    n=len(par); pid=np.full(n,-1,np.int32); pl=[0.0]; pl.pop(); pp=[0]; pp.pop(); 
    for i in range(n):
        q=par[i]
        if q<0: continue
        if par[q]<0 or nc[q]>1 or pl[pid[q]]+st[i]>Lmax:
            pid[i]=len(pl); pl.append(st[i]); pp.append(pid[q])
        else: pid[i]=pid[q]; pl[pid[i]]+=st[i]
    return pid,np.array(pl),np.array(pp)
def feats(par,um,F,Lmax=8.0):
    pid,L,pp,st,nc=pieces(par,um,Lmax); m=len(L); k=np.where(pid>=0)[0]; p=pid[k]; F=F.astype(np.float64)
    cnt=np.bincount(p,minlength=m).astype(float); X=[]
    o=np.lexsort((np.zeros(len(k)),p)); s=np.r_[0,np.cumsum(cnt)[:-1]].astype(int)
    for j in range(7):
        f=F[k,j]; mu=np.bincount(p,f,m)/cnt; X.append(mu)
        if j in(0,2,3):
            oo=np.lexsort((f,p)); X.append(f[oo][s+(0.15*cnt).astype(int)])
        if j in(0,2): X.append(np.sqrt(np.maximum(np.bincount(p,f*f,m)/cnt-mu*mu,0)))
    first=np.full(m,-1); last=np.full(m,-1); last[p]=k; first[p[::-1]]=k[::-1]; a=um[par[first]]; b=um[last]
    ch=np.linalg.norm(b-a,axis=1); X+= [np.minimum(L,8),ch/np.maximum(L,.1),np.abs(b[:,2]-a[:,2])/np.maximum(ch,.5)]
    kids=np.bincount(pp[pp>=0],minlength=m); X.append((kids==0).astype(float)); 
    # subtree length & length-weighted mean of the main contrast features downstream; ancestors' running mean
    G=[X[i].copy() for i in (0,3,6)]; G=np.array(G).T; sl=L.copy(); sg=G*L[:,None]
    for i in range(m-1,-1,-1):
        if pp[i]>=0: sl[pp[i]]+=sl[i]; sg[pp[i]]+=sg[i]
    up=G.copy(); dep=np.zeros(m); mn=G.copy()
    for i in range(m):
        q=pp[i]
        if q>=0: up[i]=.75*up[q]+.25*G[i]; dep[i]=dep[q]+L[q]; mn[i]=np.minimum(mn[q],G[i])
    X+= [np.log1p(sl),np.log1p(dep)]+list((sg/sl[:,None]).T)+list(up.T)+list(mn.T)
    dirv=(b-a)/np.maximum(ch,.1)[:,None]; cs=np.where(pp>=0,(dirv*dirv[pp]).sum(1),1.); X.append(cs)
    dens=np.log1p(cKDTree(um[k][::3]).query_ball_point(um[last],8.0,return_length=True)); X.append(dens)
    return np.array(X).T.astype(np.float32),pid,L,pp
def dp(prob,L,pp,bias=0.5,kmin=0.0):
    """keep the connected-to-seed subforest maximising sum L*(p-bias)"""
    g=L*(prob-bias); v=_dp(g,pp); return v
@njit(cache=True)
def _dp(g,pp):
    m=len(g); s=g.copy()
    for i in range(m-1,-1,-1):
        if pp[i]>=0 and s[i]>0: s[pp[i]]+=s[i]
    keep=np.zeros(m,np.bool_)
    for i in range(m): keep[i]=s[i]>0 and (pp[i]<0 or keep[pp[i]])
    return keep
def loadc(c):
    z=dict(np.load(f'cand/{c}.npz')); z['X'],z['pid'],z['L'],z['pp']=feats(z['par'],z['um'],z['F'])
    p,q=z['p'],z['q'].astype(int); e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); z['G']=h.dens(p[e],p[q[e]]); 
    k=np.where(z['pid']>=0)[0]; near=cKDTree(z['G']).query(z['um'][k])[0]<=2.0; z['y']=np.bincount(z['pid'][k],near,len(z['L']))/np.bincount(z['pid'][k],minlength=len(z['L'])); return z
def score(z,keep):
    k=np.where((z['pid']>=0))[0]; k=k[keep[z['pid'][k]]]; par={int(a):int(b) for a,b in zip(z['vox'][k],z['vox'][z['par'][k]])}
    return h.evaluate(par,set(z['seeds'].tolist()),tuple(z['shape']),z['sp'],z['p'],z['q'].astype(int),z['d'],Cap(z['cap'],z['shape']))
class Cap:
    def __init__(s,c,sh): s.m=np.zeros(int(np.prod(sh)),bool); s.m[c]=True; s.m=s.m.reshape(tuple(sh))
    def __getitem__(s,i): return s.m[i]
@njit(cache=True)
def spur(par,st,keep,smin):
    """longest-path rule: at each fork keep the longest branch, and other branches only if >= smin um"""
    n=len(par); H=np.zeros(n); best=np.full(n,-1,np.int32)
    for i in range(n-1,-1,-1):
        q=par[i]
        if q>=0 and keep[i] and H[i]+st[i]>H[q]: H[q]=H[i]+st[i]; best[q]=i
    o=np.zeros(n,np.bool_)
    for i in range(n):
        q=par[i]
        if q<0: o[i]=True
        elif keep[i] and o[q] and (H[i]+st[i]>=smin or (best[q]==i and par[q]>=0)): o[i]=True
    return o
def nodes(z,kp,smin=5.0):
    par=z['par']; k=np.zeros(len(par),bool); a=z['pid']>=0; k[a]=kp[z['pid'][a]]; st=np.where(par>=0,np.linalg.norm(z['um']-z['um'][par],axis=1),0.)
    return spur(par,st,k,smin)&(par>=0)
def score_nodes(z,k):
    k=np.where(k)[0]; par={int(a):int(b) for a,b in zip(z['vox'][k],z['vox'][z['par'][k]])}
    return h.evaluate(par,set(z['seeds'].tolist()),tuple(z['shape']),z['sp'],z['p'],z['q'].astype(int),z['d'],Cap(z['cap'],z['shape']))
