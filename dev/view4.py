import sys,glob,cv2,numpy as np; from axd import *; import h; from t2 import prep; from scipy.spatial import cKDTree
def panel(c,mode='auto',size=520):
    p,q,sp,im,st,d=prep(c); m=np.clip(im.astype(np.float32)-np.median(im.reshape(len(im),-1),1)[:,None,None],0,None).max(0); f=size/max(m.shape); g=cv2.cvtColor(cv2.resize((255*np.clip(m/np.percentile(m,99.7),0,1)**.5).astype(np.uint8),None,fx=f,fy=f,interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR); a=(g*.4).astype(np.uint8); H=im.shape[0]*sp[2]; zz=np.zeros((130,g.shape[1],3),np.uint8); G=h.dens(p[q>=0],p[q[q>=0]]); t=cKDTree(G); X_=[]
    for fn in sorted(glob.glob(f'e2e/{mode}4/{c}_auto*.swc')):
        pr,x,s=tree(fn); X_.append(x); df=t.query(x)[0]
        for i in range(1,len(x)):
            j=pr[i]; 
            if j==0: continue
            col=(255,60,255) if s[i,1]==2 else ((90,210,60) if df[i]<=3 else (60,60,255)); P=lambda v:(int(v[0]/sp[0]*f),int(v[1]/sp[1]*f)); cv2.line(a,P(x[i]),P(x[j]),col,2 if s[i,1]==2 else 1,cv2.LINE_AA); Z=lambda v:(int(v[0]/sp[0]*f),int(v[2]/H*128)); cv2.line(zz,Z(x[i]),Z(x[j]),col,1)
        cv2.circle(a,(int(x[0,0]/sp[0]*f),int(x[0,1]/sp[1]*f)),6,(0,230,255),2); cv2.circle(zz,(int(x[0,0]/sp[0]*f),int(x[0,2]/H*128)),4,(0,230,255),2)
    X_=np.vstack(X_); e=np.where((q>=0))[0]; dd=cKDTree(X_).query(p[e])[0]
    for i,k in zip(e,dd):
        if k>3: cv2.line(a,(int(p[i,0]/sp[0]*f),int(p[i,1]/sp[1]*f)),(int(p[q[i],0]/sp[0]*f),int(p[q[i],1]/sp[1]*f)),(255,140,40),1,cv2.LINE_AA)
    o=np.vstack([np.hstack([g,a]),np.hstack([zz*0,zz])]); cv2.putText(o,c+' '+mode,(6,18),0,.55,(255,255,255),1,cv2.LINE_AA); return o
def sheet(cs,fn,mode='auto',cols=2,size=430):
    T=[panel(c,mode,size) for c in cs]; H=max(t.shape[0] for t in T); W=max(t.shape[1] for t in T); T=[np.pad(t,((0,H-t.shape[0]),(0,W-t.shape[1]),(0,0))) for t in T]
    while len(T)%cols: T.append(T[0]*0)
    cv2.imwrite(fn,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]),[cv2.IMWRITE_JPEG_QUALITY,85])
if __name__=='__main__': sheet(sys.argv[2].split(','),sys.argv[1],sys.argv[3] if len(sys.argv)>3 else 'auto')
