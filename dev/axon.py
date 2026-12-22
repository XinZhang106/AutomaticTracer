import sys,json,pickle,numpy as np,cv2; import ev4; from ev4 import *
def find_axon(par,um,b,minlen=50.,chain=.6,straight=.55,above=.25,debug=False):
    """one cell, parents first. returns bool mask (nodes of the axon) and info"""
    n=len(par); st=E._steps(par,um); c=np.array(b['xyz_um']); D=np.linalg.norm(um-c,axis=1); far=D>b['r_um']+10
    dz=um[:,2]-c[2]; w=st*far; 
    if w.sum()<100: return np.zeros(n,bool),None
    side=np.sign((w*dz).sum()) or 1.; s=dz*side; o=np.argsort(s[far]); cw=np.cumsum(w[far][o]); zd=float(s[far][o][np.searchsorted(cw,cw[-1]*.5)])
    T=w.copy(); Hs=w*s; H=np.zeros(n); tip=np.arange(n)
    for i in range(n-1,-1,-1):
        q=par[i]
        if q>=0:
            T[q]+=T[i]; Hs[q]+=Hs[i]
            if H[i]+st[i]*far[i]>H[q]: H[q]=H[i]+st[i]*far[i]; tip[q]=tip[i]
    m=Hs/np.maximum(T,1e-6); k=(par>=0)&(H>=minlen)
    ch=H/np.maximum(T,1e-6); sr=np.linalg.norm(um[tip]-um,axis=1)/np.maximum(H,1e-6)
    lim=min(.25*zd,3.0) if zd>0 else 0
    ok=k&(m<=lim)&(ch>=chain)&(sr>=straight)&(zd-m>=5)
    if not ok.any(): return np.zeros(n,bool),dict(zd=zd,n=0,best=float(m[k].min()) if k.any() else None)
    v=np.where(ok)[0]; sc=H[v]*(zd-m[v]); v=int(v[np.argmax(sc)])
    # climb while the parent's subtree is still essentially this neurite
    while par[v]>=0 and ok[par[v]]: v=par[v]
    a=np.zeros(n,bool); a[v]=True
    for i in range(v+1,n):
        if par[i]>=0 and a[par[i]]: a[i]=True
    return a,dict(zd=round(zd,1),height=round(float(m[v]),1),length=round(float(H[v])),total=round(float(T[v])),chain=round(float(ch[v]),2),straight=round(float(sr[v]),2),frac=round(float(T[v]/T[par<0].sum()),2))
def cells(c):
    z=load(c); o,pp,U,r,lab=pickle.load(open(f'atree/{c}.pkl','rb'))
    for l,b in enumerate(z['body']):
        k=np.where(lab==l+1)[0]; ix=np.full(len(lab),-1); ix[k]=np.arange(len(k)); yield b,np.where(pp[k]>=0,ix[pp[k]],-1),U[k],r[k]
def draw(c,size=560):
    z=load(c); im=img(c).astype(np.float32); sp=z['sp']; m=np.clip(im-np.median(im.reshape(len(im),-1),1)[:,None,None],0,None); m1=m.max(0); f=size/max(m1.shape); g=(255*np.clip(m1/np.percentile(m1,99.7),0,1)**.5).astype(np.uint8); g=cv2.cvtColor(cv2.resize(g,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR); a=(g*.45).astype(np.uint8); zz=np.zeros((160,g.shape[1],3),np.uint8); H=z['shape'][0]*sp[2]; msg=[]
    for b,p2,U,r in cells(c):
        ax,i=find_axon(p2,U,b); msg.append(i); 
        for col,q in (((90,200,60),~ax),((255,60,255),ax)):
            for j in np.where(q&(p2>=0))[0]:
                x,y=U[j],U[p2[j]]; P=lambda v:(int(v[0]/sp[0]*f),int(v[1]/sp[1]*f)); cv2.line(a,P(x),P(y),col,1+int(col[0]==255),cv2.LINE_AA); Z=lambda v:(int(v[0]/sp[0]*f),int(v[2]/H*158)); cv2.line(zz,Z(x),Z(y),col,1)
        cb=b['xyz_um']; cv2.circle(zz,(int(cb[0]/sp[0]*f),int(cb[2]/H*158)),5,(0,230,255),2); cv2.circle(a,(int(cb[0]/sp[0]*f),int(cb[1]/sp[1]*f)),6,(0,230,255),2)
    out=np.vstack([np.hstack([g,a]),np.hstack([zz*0,zz])]); cv2.putText(out,c+' '+str([ (i or {}).get('length','-') for i in msg]),(6,18),0,.5,(255,255,255),1,cv2.LINE_AA); print(c,msg,flush=True); return out
def sheet(cs,fn,cols=2):
    T=[draw(c,430) for c in cs]; H=max(t.shape[0] for t in T); W=max(t.shape[1] for t in T); T=[np.pad(t,((0,H-t.shape[0]),(0,W-t.shape[1]),(0,0))) for t in T]
    while len(T)%cols: T.append(T[0]*0)
    cv2.imwrite(fn,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]),[cv2.IMWRITE_JPEG_QUALITY,85])
if __name__=='__main__': sheet(sys.argv[2].split(','),sys.argv[1])
