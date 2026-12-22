import json,numpy as np,learn,sp
from scipy.spatial import cKDTree
def shadow(um,F,keep,rxy,rz,ratio):
    """node lies in the depth blur of a clearly brighter kept node (close in xy, displaced in z)"""
    k=np.where(keep)[0]; s=np.array([1/rxy,1/rxy,1/rz]); X=um[k]*s; f=F[k,0]; t=cKDTree(X); out=np.zeros(len(um),bool)
    D,I=t.query(X,k=60,distance_upper_bound=1.0); ok=np.isfinite(D); I=np.where(ok,I,0)
    dz=np.abs(um[k][:,2][:,None]-um[k][:,2][I]); out[k]=(ok&(f[I]>f[:,None]+np.log(ratio))&(dz>1.0)).any(1); return out
if __name__=='__main__':
    V=[None,(1.5,5,1.5,.5),(1.5,8,1.5,.5),(2,8,2,.5),(2.5,8,1.5,.5),(2,8,1.5,.3)]; o={v:{} for v in V}
    for c in sp.cs:
        z=learn.loadc(c); pid=z['pid']; m=pid>=0; n=len(z['L'])
        for v in V:
            pr=sp.P[c].copy()
            if v:
                kp=learn.dp(pr,z['L'],z['pp'],.4); nk=np.zeros(len(pid),bool); nk[m]=kp[pid[m]]; s=shadow(z['um'],z['F'],nk,*v[:3]); share=np.bincount(pid[m],s[m],n)/np.bincount(pid[m],minlength=n); pr=np.where(share>v[3],np.minimum(pr,.1),pr)
            kp=learn.dp(pr,z['L'],z['pp'],.4); o[v][c]=learn.score_nodes(z,sp.nodes(z,kp,(6,5,25)))
    for v in V:
        g=lambda q,k:np.mean([o[v][c][k] for c in sp.cs if c in q]); f=lambda q:np.mean([2*o[v][c]['P15']*o[v][c]['R15']/(o[v][c]['P15']+o[v][c]['R15']) for c in sp.cs if c in q]); A,R=sp.A,sp.R
        print(v,'AC P %.3f R %.3f F %.3f F1.5 %.3f | RGC P %.3f R %.3f F %.3f F1.5 %.3f'%(g(A,'P'),g(A,'R'),g(A,'F'),f(A),g(R,'P'),g(R,'R'),g(R,'F'),f(R)),flush=True)
