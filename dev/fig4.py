import sys,glob,cv2,numpy as np; from axd import *; import tifffile
COL=[((90,215,70),(60,160,40)),((255,170,60),(200,120,30)),((90,190,255),(40,130,220)),((210,120,255),(150,70,200))]
def fig(c,size=640):
    im=tifffile.imread(e2e.fn(c)).astype(np.float32); sp=swc(c)[3]; m=np.clip(im-np.median(im.reshape(len(im),-1),1)[:,None,None],0,None).max(0); f=size/max(m.shape); g=cv2.cvtColor(cv2.resize((255*np.clip(m/np.percentile(m,99.7),0,1)**.5).astype(np.uint8),None,fx=f,fy=f,interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR); H=im.shape[0]*sp[2]; b=np.full_like(g,18); zz=np.full((max(60,int(H/sp[0]*f)),g.shape[1],3),18,np.uint8); K=16
    for n,fn in enumerate(sorted(glob.glob(f'e2e/auto4/{c}_auto*.swc'))):
        pr,x,a=tree(fn); s=f/sp[0]
        for i in range(1,len(x)):
            j=pr[i]
            if j==0: continue
            col=(255,60,255) if a[i,1]==2 else COL[n%4][0]; t=max(1,int(round(2*a[i,5]*s))); P=lambda v:(int(v[0]*s*K),int(v[1]*s*K)); cv2.line(b,P(x[i]),P(x[j]),col,t,cv2.LINE_AA,4); Z=lambda v:(int(v[0]*s*K),int(v[2]*s*K)); cv2.line(zz,Z(x[i]),Z(x[j]),col,1,cv2.LINE_AA,4)
        cv2.circle(b,(int(x[0,0]*s),int(x[0,1]*s)),int(a[0,5]*s),(0,215,255),-1,cv2.LINE_AA); cv2.circle(zz,(int(x[0,0]*s),int(x[0,2]*s)),int(a[0,5]*s),(0,215,255),-1,cv2.LINE_AA)
    bar=int(50/sp[0]*f); cv2.line(b,(b.shape[1]-bar-12,b.shape[0]-14),(b.shape[1]-12,b.shape[0]-14),(255,255,255),2); cv2.putText(b,'50 um',(b.shape[1]-bar-12,b.shape[0]-22),0,.45,(255,255,255),1,cv2.LINE_AA)
    o=np.hstack([g,np.full((g.shape[0],6,3),90,np.uint8),b]); z=np.hstack([np.zeros((zz.shape[0],g.shape[1]+6,3),np.uint8),zz]); cv2.putText(z,c+': side view (depth down) ->',(8,24),0,.5,(230,230,230),1,cv2.LINE_AA); return np.vstack([o,z])
def main(cs,fn,size=600):
    T=[fig(c,size) for c in cs]; W=max(t.shape[1] for t in T); T=[np.pad(t,((0,14),(0,W-t.shape[1]),(0,0))) for t in T]; cv2.imwrite(fn,np.vstack(T),[cv2.IMWRITE_JPEG_QUALITY,88])
if __name__=='__main__': main(sys.argv[2].split(','),sys.argv[1])
