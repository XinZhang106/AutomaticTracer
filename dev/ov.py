import numpy as np,cv2
from scipy.spatial import cKDTree
import h
from common import *
from common import root
def overlay(c,k,v,seeds,shape,out,scale=None,tol=3.,crop=None,side=True):
    p,q,_,sp=swc(c); im=img(c).astype(np.float32); S=np.array(sp)
    med=np.median(im.reshape(len(im),-1),axis=1)[:,None,None]; mp=np.clip(im-med,0,None).max(0)
    hi=np.percentile(mp,99.7); g=(255*np.clip(mp/hi,0,1)**.45).astype(np.uint8)
    f=scale or max(1,int(round(1000/max(g.shape)))); g=cv2.resize(g,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
    um=lambda i:np.c_[np.unravel_index(np.asarray(i,np.int64),shape)][:,::-1]*S if False else np.stack(np.unravel_index(np.asarray(i,np.int64),shape)[::-1],1)*S
    A,B_=um(k),um(v); e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G,H=p[e],p[q[e]]; Sd=um(seeds)
    ta=cKDTree(h.dens(G,H)); da=ta.query(A)[0]; dg=cKDTree(np.vstack([h.dens(A,B_),Sd]) if len(A) else Sd).query(G)[0]
    a=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR); b=(a*.55).astype(np.uint8)
    P=lambda x:tuple(int(round(t)) for t in ((x[0]/S[0]+.5)*f,(x[1]/S[1]+.5)*f))
    for x,y,d in zip(G,H,dg):
        if d>tol: cv2.line(b,P(x),P(y),(255,120,60),2,cv2.LINE_AA)
    for x,y,d in zip(A,B_,da): cv2.line(b,P(x),P(y),(90,220,60) if d<=tol else (60,60,255),1,cv2.LINE_AA)
    for x in Sd: cv2.circle(b,P(x),1,(0,230,255),-1)
    o=np.hstack([a,b]) if side else b
    cv2.imwrite(out,o,[cv2.IMWRITE_JPEG_QUALITY,88])
