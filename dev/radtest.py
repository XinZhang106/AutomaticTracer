import numpy as np,post; E=post.E; from scipy import ndimage as ndi
def forward(r,sxy,sz,step=.05):
    """HWHM and integral (in-plane profile through the centre) of a uniform cylinder blurred by sxy (across), sz (depth)"""
    L=max(6*sxy,3*r)+r+1; x=np.arange(-L,L+step/2,step); z=np.arange(-4*sz-r,4*sz+r+step/2,step)
    C=np.clip((r-np.hypot(x[:,None],z[None]))/step+.5,0,1); g=np.exp(-z**2/2/sz**2); g/=g.sum()+0; p=C@g; p=ndi.gaussian_filter1d(p,sxy/step,mode='constant'); c=len(x)//2; h=p[c]/2; i=c+np.argmax(p[c:]<h); w=(i-c-(h-p[i])/(p[i-1]-p[i]))*step; return w,p.sum()*step,p[c]
def synth(r,px,pz,sxy,sz,rng,snr=20,ang=.4,n=60):
    """tilted straight cylinder rendered with supersampling"""
    ss=4; W=14.; nx=int(W/px); nz=int(14/pz); X=(np.arange(nx*ss)+.5)/ss*px; Zc=(np.arange(nz*ss)+.5)/ss*pz; c=np.array([W/2,W/2,7.]); d=np.array([np.cos(ang),np.sin(ang),0]); Y=X
    yy,xx=np.meshgrid(Y-c[1]+rng.uniform(-px,px)/2,X-c[0],indexing='ij'); perp=-xx*d[1]+yy*d[0]; zz=Zc-c[2]+rng.uniform(-pz,pz)/2; e=px/ss
    V=np.clip((r-np.sqrt(perp[None]**2+zz[:,None,None]**2))/e+.5,0,1).astype(np.float32); V=ndi.gaussian_filter(V,[sz/pz*ss,sxy/px*ss,sxy/px*ss]); V=V.reshape(nz,ss,nx,ss,nx,ss).mean((1,3,5)); return V,c,d
def measure(V,c,d,px,pz):
    sm=ndi.gaussian_filter(V,[.5/pz,.2/px,.2/px]); t=np.arange(-3.5,3.5,.3); um=np.c_[c[0]-px/2+t*d[0],c[1]-px/2+t*d[1],np.full(len(t),c[2]-pz/2)]; dd=np.repeat(d[None,:2],len(t),0); w=E.half_width(sm,um,dd,(pz,px,px),5.); return np.median(w)
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for px,pz,sxy,sz in ((.44,.5,.2,.9),(.8,.5,.25,1.0),(.62,.2,.2,.6),(.2,.2,.12,.4)):
        s=np.sqrt(sxy**2+.2**2+px**2/12+px**2/6); zz=np.sqrt(sz**2+.5**2); print('pixel',px,'psf',sxy,sz)
        for r in (.1,.2,.3,.4,.6,.8,1.2,2.0):
            w=[]
            for k in range(4): V,c,d=synth(r,px,pz,sxy,sz,rng,ang=rng.uniform(0,3)); V=V+rng.normal(0,V.max()/20,V.shape); w.append(measure(V,c,d,px,pz))
            print('  true %.2f measured half width %.2f ± %.2f  model %.2f'%(r,np.mean(w),np.std(w),forward(r,s,zz)[0]))
