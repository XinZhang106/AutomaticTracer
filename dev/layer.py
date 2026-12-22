import os
import json,sys,numpy as np; from axd import *; import h; from scipy.spatial import cKDTree
def plane(par,um,c,rs,wt=None):
    st=E._steps(par,um); far=np.linalg.norm(um-c,axis=1)>rs+10; w=st*far*(1 if wt is None else wt); k=np.where(w>0)[0]; dz=um[:,2]-c[2]; A=np.c_[(um[:,:2]-c[:2])/100.,np.ones(len(um))]; b=np.zeros(3); v=w[k].copy(); b[2]=np.median(dz[k])
    for _ in range(12): b=np.linalg.solve((A[k]*v[:,None]).T@A[k]+np.diag([.02,.02,0])*v.sum(),(A[k]*v[:,None]).T@dz[k]); v=w[k]/np.maximum(np.abs(dz[k]-A[k]@b),1.)
    s=dz-A[:,:2]@b[:2]; o=k[np.argsort(s[k])]; cw=np.cumsum(w[o]); q=lambda f:float(s[o][np.searchsorted(cw,cw[-1]*f)]); mid=q(.5); sg=1. if mid>=0 else -1.; return s*sg,mid*sg,1.4826*np.median(np.abs(s[k]-mid))
def junk(par,um,c,rs,ax,p,kind=None):
    n=len(par); s,mid,mad=plane(par,um,c,rs); D=np.linalg.norm((um-c)[:,:2],axis=1); a,b,dmin,frac=p; lim=min(a*mid,mid-b); 
    if mid<2: return np.zeros(n,bool),mid,mad
    fl=(s<lim)&(D>rs+dmin); st=E._steps(par,um); T=st.copy(); S=st*fl
    for i in range(n-1,0,-1): T[par[i]]+=T[i]; S[par[i]]+=S[i]
    cut=np.zeros(n,bool)
    for i in range(1,n):
        q=par[i]; cut[i]=(cut[q] or (fl[i] and S[i]>frac*T[i])) and not ax[i]
    return cut,mid,mad
if __name__=='__main__':
    S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; F={r['cell']:r for r in json.load(open('f_auto.json'))}; V=[None,(.3,3,15,.6),(.4,3,15,.6),(.5,3,15,.6),(.4,4,15,.6),(.4,3,15,.8),(.5,2.5,10,.5)]; O={v:{} for v in V}
    for c in S['tune']+S['rtune']:
        if Q[c]<.9 or not F[c].get('file'): continue
        pr,x,a=tree(F[c]['file']); p,q,_,sp=swc(c); ps=np.c_[[E.smooth_tree(q,p[:,j],2) for j in range(3)]].T; e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=h.dens(ps[e],ps[q[e]]); ax=a[:,1]==2; R=a[0,5]+4; G2=G[np.linalg.norm(G-x[0],axis=1)>R]; tg=cKDTree(G)
        for v in V:
            k=np.ones(len(x),bool); 
            if v: cut,mid,mad=junk(pr,x,x[0],a[0,5],ax,v); k=~cut
            k[0]=False; k&=pr>0; A_=h.dens(x[k&~ax],x[pr[k&~ax]]); A_=A_[np.linalg.norm(A_-x[0],axis=1)>R]; AA=h.dens(x[k],x[pr[k]]); da=tg.query(A_)[0]; dg=cKDTree(AA).query(G2)[0]; P,Rr=(da<=3).mean(),(dg<=3).mean(); O[v][c]=(P,Rr,2*P*Rr/(P+Rr+1e-9),mid if v else 0)
    for v in V:
        for n in('tune','rtune'): q=[c for c in S[n] if c in O[v]]; m=np.array([O[v][c][:3] for c in q]); print(v,n,'P %.3f R %.3f F %.3f med %.3f'%(*m.mean(0),np.median(m[:,2])))
    v=V[2]; print([(c,round(O[v][c][3],1),'%.2f/%.2f>%.2f/%.2f'%(*O[None][c][:2],*O[v][c][:2])) for c in O[v] if abs(O[v][c][2]-O[None][c][2])>.005])
