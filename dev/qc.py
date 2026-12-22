import json,sys,numpy as np,os
sys.path.insert(0,'../automatictracer/auto_dendrite')
from common import *; from t2 import prep; import adaptive_engine as E; from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
def f(c):
    p,q,sp,im,st,d=prep(c); s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s for s in s3]); del a,im
    P=dict(E.DEFAULTS); P['spacing']=s3; sv=E._vox([x for x in st['paths'] if x['swctype']=='1'],sm.shape); cap=E.soma_mask(sm,sv,P); dv=E._vox([x for x in st['paths'] if x['swctype']!='1'],sm.shape)
    ins=float(cap[tuple(dv.T)].mean()); v=np.minimum(np.round(p/np.array(sp)).astype(int),np.array(sm.shape[::-1])-1); v=v[d>25]; 
    if len(v)>3000: v=v[::len(v)//3000]
    g=lambda dz,dy,dx: sm[np.clip(v[:,2]+dz,0,sm.shape[0]-1),np.clip(v[:,1]+dy,0,sm.shape[1]-1),np.clip(v[:,0]+dx,0,sm.shape[2]-1)]
    on=np.max([g(0,i,j) for i in(-1,0,1) for j in(-1,0,1)],0); r=int(round(4/sp[0])); an=np.arange(0,2*np.pi,np.pi/6); ring=np.array([g(0,int(round(r*np.sin(t))),int(round(r*np.cos(t)))) for t in an]); bg=np.median(ring,0)
    x=sm.ravel()[::max(1,sm.size//1000000)]; x=x[x!=0]; noise=1.4826*np.median(abs(x-np.median(x)))+1e-6
    z=int(round(5/sp[2])); off=np.median(np.r_[g(z,0,0)-bg,g(-z,0,0)-bg])
    # contrast against the surrounding ring, relative to dendrite brightness: 1 = isolated on dark, 0 = invisible
    con=float(np.median((on-bg)/(np.abs(on)+np.abs(bg)+1e-6))); cnr=float(np.median((on-bg)/noise)); vis=float(np.mean(on>bg+3*noise))
    return dict(cell=c,starter_in_soma=ins,contrast=con,cnr=cnr,visible=vis,depth=float(np.median(on-bg)/max(np.median(np.maximum(g(z,0,0),g(-z,0,0))-bg),1e-6)))
if __name__=='__main__':
    S=json.load(open('split.json')); 
    with ProcessPoolExecutor(2,max_tasks_per_child=4) as ex: o=list(ex.map(f,S['tune']+S['rtune']+S['test']+S['rtest']))
    json.dump(o,open('qc.json','w')); cv=json.load(open('cv2.json')); te={r['cell']:r for f in ('test_ad_a.json','test_ad_r.json') for r in json.load(open(f))}
    for r in o: k=r['cell']; print(k,'inSoma %.2f contrast %.2f cnr %.1f visible %.2f depth %.1f'%(r['starter_in_soma'],r['contrast'],r['cnr'],r['visible'],r['depth']),'F %.2f'%(cv[k]['F'] if k in cv else te[k]['F']),'tune' if k in cv else 'TEST')
