import sys,json,pickle,numpy as np; import ev4; from ev4 import *; from scipy import ndimage as ndi
RG=np.array([.05,.1,.15,.2,.3,.4,.5,.6,.8,1.,1.3,1.7,2.2,3.,4.])
def curve(sp,sxy,sz,rg=RG):
    """expected (half width, peak) for each true radius at this voxel size, using the same smoothing and measurement"""
    pz,px=sp[0],sp[2]; W=[];K=[]
    for r in rg:
        ws=[];ks=[]
        for ang in (.3,1.1,2.6):
            half=max(6.,r*2+4); st=px/4; t=np.arange(-half,half,px); y,x=np.meshgrid(t,t,indexing='ij'); u=-x*np.sin(ang)+y*np.cos(ang)
            # cross-section (u,z) finely sampled, blurred, then sampled at pixel positions
            du=.04; uu=np.arange(-half*1.5,half*1.5,du); zz=np.arange(-r-4*sz-.5,r+4*sz+.5,du); C=np.clip((r-np.hypot(uu[:,None],zz[None]))/du+.5,0,1)
            szt=np.sqrt(sz**2+.5**2+pz**2/12); g=np.exp(-zz**2/2/szt**2); g/=g.sum(); q=ndi.gaussian_filter1d(C@g,np.sqrt(sxy**2+px**2/12)/du); im=np.interp(u,uu,q); im=ndi.gaussian_filter(im,.2/px)[None].repeat(2,0)
            s=np.arange(-1.5,1.5,.21); c=half; um=np.c_[c+s*np.cos(ang),c+s*np.sin(ang),np.zeros(len(s))]; d=np.repeat([[np.cos(ang),np.sin(ang)]],len(s),0); ws.append(np.median(E.half_width(im,um,d,sp,5.))); ks.append(np.median(ndi.map_coordinates(im[0],[um[:,1]/px,um[:,0]/px],order=1)))
        W.append(np.mean(ws));K.append(np.mean(ks))
    return np.maximum.accumulate(W),np.maximum.accumulate(K)
def peak(sm,U,sp,d):
    m=np.c_[-d[:,1],d[:,0]]; f=lambda t:ndi.map_coordinates(sm,[U[:,2]/sp[0],(U[:,1]+m[:,1]*t)/sp[1],(U[:,0]+m[:,0]*t)/sp[2]],order=1,mode='nearest'); P=np.array([f(t) for t in np.arange(-.8,.81,.2)]).max(0); bg=np.median([f(t) for t in(-5,-4,4,5)],0); return P-bg
def measure(c,o,pp,U,verbose=True):
    im=img(c); z=load(c); sp3=z['sp']; sp=(sp3[2],sp3[1],sp3[0]); a=E.flatten_background(im); sat=im>=.98*im.max(); sm=ndi.gaussian_filter(a,[.5/sp[0],.2/sp[1],.2/sp[2]]); d=E.direction_xy(pp,U); w=E.smooth_tree(pp,E.half_width(sm,U,d,sp,5.),6); pk=E.smooth_tree(pp,peak(sm,U,sp,d),6)
    kk0=(pp>=0)&(np.min([np.linalg.norm(U-np.array(b['xyz_um']),axis=1)-b['r_um'] for b in z['body']],0)>5); w5=np.percentile(w[kk0],5); S=[(s,curve(sp,s,.8,np.array([.15]))[0][0]) for s in(.08,.15,.22,.3,.4,.5)]; sx=float(np.interp(w5,[x[1] for x in S],[x[0] for x in S])); W,K=curve(sp,sx,.8); W=W+np.arange(len(W))*1e-4; r=np.interp(w,W,RG); res=r>=np.interp(W[1]*1.35,W,RG); vs=ndi.map_coordinates(sat.astype(np.float32),[U[:,2]/sp[0],U[:,1]/sp[1],U[:,0]/sp[2]],order=1)>.2
    k=pk/np.interp(r,RG,K); q=res&~vs&(r<1.6)&kk0; kk=np.median(k[q]) if q.sum()>50 else np.nan; ri=np.interp(pk/kk,K,RG); 
    if verbose: print(c,'px %.2f w5 %.2f psf %.2f | resolved %.2f above r=%.2f sat %.2f | k spread p25/p75 rel %.2f/%.2f | corr log(r_w,r_i) in resolved %.2f | r p10/50/90 %s | r_i of unresolved p10/50/90 %s'%(sp[2],w5,sx,res[kk0].mean(),np.interp(W[1]*1.35,W,RG),vs[kk0].mean(),*(np.percentile(k[q],[25,75])/kk if q.sum()>50 else (0,0)),np.corrcoef(np.log(r[q]),np.log(np.maximum(ri[q],.05)))[0,1] if q.sum()>50 else 0,np.round(np.percentile(r[kk0],[10,50,90]),2),np.round(np.percentile(ri[~res&kk0],[10,50,90]),2)),flush=True)
    return w,pk,r,ri,res
if __name__=='__main__':
    for c in '061919Bc3 070320Ac12 040419Ac3 042420Ac6 090914Ac9 033116Ac2 100915Ac1 073119Bc13 061025Ac5 080725Ac6 051625Bc2 111424Ac3'.split():
        o,pp,U,r,lab=pickle.load(open(f'atree/{c}.pkl','rb')); measure(c,o,pp,U)
