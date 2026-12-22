import v021n as b, numpy as np
from scipy import ndimage as ndi
DEFAULTS=dict(b.DEFAULTS,alpha=0.155,k=4.0,bg_um=0.0,dark=0.667,ref=0.69,sigma_um=0.35)
def pre(im,p):
    sp=p['spacing']; a=im.astype(np.float32)
    # padding: exact zeros in a stack whose real background sits well above zero (stitched mosaics)
    pad=None
    z=(im==0)
    if 0.005<z.mean()<0.9:
        lo=np.percentile(im[~z][::max(1,(~z).sum()//400000)],1)
        if lo>0.2*np.median(im[~z][::max(1,(~z).sum()//400000)]) and lo>20: pad=ndi.binary_opening(z,np.ones((1,5,5)))
    if pad is not None and pad.any():
        for k in range(len(a)):
            v=~pad[k]; a[k][pad[k]]=np.median(a[k][v]) if v.sum()>100 else 0
        if (~pad).reshape(len(a),-1).sum(1).min()<=100: a[(~pad).reshape(len(a),-1).sum(1)<=100]=np.median(a)
    sm=ndi.gaussian_filter(a,[p['sigma_um']/s for s in sp]); sm-=np.median(sm.reshape(len(sm),-1),axis=1)[:,None,None]
    if p['bg_um']>0:
        s=p['bg_um']; sm-=np.maximum(ndi.uniform_filter(sm,[max(1,int(2*s/sp[0])|1),max(1,int(4*s/sp[1])|1),max(1,int(4*s/sp[2])|1)]),0)
    if pad is not None: sm[ndi.binary_dilation(pad,np.ones((3,5,5)))]=0
    return sm
def calib(nm,st,p):
    v=np.vstack([q['pts'] for q in st['paths'] if q['swctype'] not in('1','2')]); v=np.round(v[:,::-1]).astype(int)
    r=int(round(1/p['spacing'][1])); mx=ndi.maximum_filter(nm[:, :, :],size=(3,2*r+1,2*r+1)) if False else nm
    I=float(np.median(nm[tuple(v.T)])); s=nm.ravel()[::max(1,nm.size//2000000)]; s=s[s!=0]
    med=np.median(s); neg=s[s<med]; noise=1.4826*np.median(np.abs(neg-med)) if len(neg) else 0.
    p=dict(p); p['T_fg']=max(p['alpha']*I,p['k']*noise,1e-3); p['T_dark']=p['dark']*p['T_fg']; p['I_ref']=p['ref']*I; p['T_axon']=.38*I
    p['cal']=(I,float(noise)); return p
def trace_volume(im,st,p):
    nm=pre(im,p); p=calib(nm,st,p)
    # Work in units where values are not < 1 (cost uses clip(norm,1))
    f=2000./p['I_ref']; nm*=f
    for k in ('T_fg','T_dark','I_ref','T_axon'): p[k]*=f
    T=b.trace(nm,st,p,log=lambda *a:None); par=b.prune(T,nm,p); return par,T
