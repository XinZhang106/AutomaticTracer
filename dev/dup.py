import json,sys,time,numpy as np,post,learn,sh,sp,h
from common import *; from t2 import prep; from scipy.spatial import cKDTree
E=post.E; P=np.load('cv2.npz'); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json')))
def sel(c):
    z=learn.loadc(c); pid=z['pid']; m=pid>=0; n=len(z['L']); pr=P[c].copy(); kp=learn.dp(pr,z['L'],z['pp'],.4); nk=np.zeros(len(pid),bool); nk[m]=kp[pid[m]]; s=sh.shadow(z['um'],z['F'],nk,1.5,5,1.5); share=np.bincount(pid[m],s[m],n)/np.bincount(pid[m],minlength=n)
    pr=np.where(share>.5,np.minimum(pr,.1),pr); kp=learn.dp(pr,z['L'],z['pp'],.4); return z,sp.nodes(z,kp,(6,5,25))
def sc(par,um,z):
    p,q=z['p'],z['q'].astype(int); d=z['d']; k=par>=0; A=h.dens(um[k],um[par[k]]); sd=um[par<0]; e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=h.dens(p[e],p[q[e]]); m=e&(d>25); Gn=h.dens(p[m],p[q[m]]); a=cKDTree(G).query(A)[0]; g=cKDTree(np.vstack([A,sd])).query(Gn)[0]
    f=lambda t:(lambda x,y:(x,y,2*x*y/(x+y+1e-9)))((a<=t).mean(),(g<=t).mean()); near=a<=3; return dict(P=f(3)[0],R=f(3)[1],F=f(3)[2],F15=f(1.5)[2],ratio=near.sum()/max((g<=3).sum(),1))
if __name__=='__main__':
    cs=[c for c in S['tune']+S['rtune'] if Q[c]>=.9]; O=[]
    for c in cs:
        t=time.time(); z,k=sel(c); im=img(c); s3=(z['sp'][2],z['sp'][1],z['sp'][0]); a=E.flatten_background(im); sm=post.ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]]); par=z['par'].astype(np.int64); um=z['um']; keep=k&(par>=0)
        p1=np.where(keep,par,np.where(par<0,-1,-2)); o,pp=post.order_nodes(p1,um); U=um[o]; d=post.direction(pp,U); w,pk,bg,off=post.halfwidth(sm,U,d,s3); r=np.clip(post.smooth(pp,w),.2,4)
        b=sc(pp,U,z); post.alias.clear(); nw=post.consolidate(pp,U,pp>=0,r); o2,p2=post.order_nodes(nw,U); a2=sc(p2,U[o2],z); O.append((b,a2)); print(c,'r med %.2f'%np.median(r),' '.join('%s %.2f>%.2f'%(x,b[x],a2[x]) for x in b),'nodes',len(o),len(o2),round(time.time()-t),flush=True)
    for x in O[0][0]: print(x,'%.3f -> %.3f'%tuple(np.mean([o[i][x] for o in O]) for i in(0,1)))
