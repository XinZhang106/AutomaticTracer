import os,sys
import json,sys,numpy as np,cv2; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite'))
import h,ovf; from common import *; from scipy.spatial import cKDTree
def panel(c,cen,half=28,dz=8,px=440,lab=''):
    p,q,sp,im,st,d,k,v,sd=ovf.load(c); S=np.array(sp); um=lambda i:np.stack(np.unravel_index(np.array(i),im.shape)[::-1],1)*S
    cen=np.array(cen); lo=np.maximum(np.round((cen-[half,half,dz])/S).astype(int),0); hi=np.minimum(np.round((cen+[half,half,dz])/S).astype(int)+1,im.shape[::-1])
    a=im[lo[2]:hi[2],lo[1]:hi[1],lo[0]:hi[0]].astype(np.float32); m=a.max(0); b=np.median(m); m=np.clip((m-b)/(np.percentile(m,99.3)-b+1e-6),0,1)**.6; f=px/max(m.shape); g=cv2.cvtColor((cv2.resize(m,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC).clip(0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    P=lambda x:tuple(int(round(t)) for t in ((x[0]/S[0]-lo[0]+.5)*f,(x[1]/S[1]-lo[1]+.5)*f)); inz=lambda x:abs(x[2]-cen[2])<=dz+1
    H=g.copy();A=g.copy(); G=h.dens(p[q>=0],p[q[q>=0]]); t=cKDTree(G)
    for i in np.where(q>=0)[0]:
        if inz(p[i]): cv2.line(H,P(p[i]),P(p[q[i]]),(255,160,40),2,cv2.LINE_AA)
    K,V=um(k),um(v); fr=t.query(K)[0]>4
    for x,y,e in zip(K,V,fr):
        if inz(x): cv2.line(A,P(x),P(y),(60,60,255) if e else (90,220,60),2,cv2.LINE_AA)
    for x in um(sd):
        if inz(x): cv2.circle(A,P(x),2,(0,230,255),-1)
    out=[]
    for z,n in ((g,lab or c),(H,'human'),(A,'automatic (red: not in human)')):
        b=np.zeros((px,px,3),np.uint8); b[:z.shape[0],:z.shape[1]]=z[:px,:px]; cv2.putText(b,n,(8,20),0,.55,(255,255,255),1,cv2.LINE_AA); out.append(b)
    return np.hstack(out)
if __name__=='__main__':
    X=json.load(open('extra.json')); sel=[int(i) for i in sys.argv[2].split(',')]; T=[]
    for i in sel:
        L,con,c,cen,sz=X[i]; T.append(panel(c,cen,half=max(28,max(sz[:2])/2+12),dz=max(8,sz[2]/2+4),lab=f'{c} +{L:.0f} um'))
    cv2.imwrite(sys.argv[1],np.vstack(T),[cv2.IMWRITE_JPEG_QUALITY,88])
