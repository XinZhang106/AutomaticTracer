import sys,numpy as np
def check(fn):
    a=np.array([[float(v) for v in l.split()] for l in open(fn) if l[0]!='#']); i,t,p=a[:,0].astype(int),a[:,1].astype(int),a[:,6].astype(int); n=len(a); ok=dict(ids=(i==np.arange(1,n+1)).all(),one_root=(p==-1).sum()==1 and p[0]==-1,order=(p[1:]<i[1:]).all() and (p[1:]>0).all(),soma=t[0]==1 and (t[1:]!=1).all(),types=set(t)<={1,2,3},radii=(a[:,5]>0).all(),finite=np.isfinite(a).all(),axon_subtree=all(t[q-1]!=2 or k==2 for k,q in zip(t[1:],p[1:])))
    s=np.linalg.norm(a[1:,2:5]-a[p[1:]-1,2:5],axis=1); s2=s[p[1:]>1]; return all(ok.values()),[k for k,v in ok.items() if not v],n,float(s2.max()) if len(s2) else 0,a
if __name__=='__main__':
    for f in sys.argv[1:]: print(f,check(f)[:4])
