import os,sys
import numpy as np,sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); import adaptive_engine as E; from radtest import synth; from scipy import ndimage as ndi
rng=np.random.default_rng(1); P=dict(E.DEFAULTS); tab={}
for name,px,pz,sxy,sz in (('2P 0.44/0.5',.44,.5,.25,.9),('2P 0.8/0.5',.8,.5,.3,1.0),('confocal 0.62/0.2',.62,.2,.2,.7),('confocal 0.2/0.35',.2,.35,.15,.5)):
    sp=(pz,px,px); W=[];tr=[]
    for r in (.15,.15,.15,.2,.3,.4,.5,.6,.8,1.0,1.5,2.0,3.0):
        for k in range(4):
            V,c,d=synth(r,px,pz,sxy,sz,rng,ang=rng.uniform(0,3)); V=V+rng.normal(0,V.max()/15,V.shape); sm=ndi.gaussian_filter(V,[.5/pz,.2/px,.2/px]); t=np.arange(-3,3,.3); um=np.c_[c[0]-px/2+t*d[0],c[1]-px/2+t*d[1],np.full(len(t),c[2]-pz/2)]; W.append(np.median(E.half_width(sm,um,np.repeat(d[None,:2],len(t),0),sp,5.))); tr.append(r)
    W=np.array(W);tr=np.array(tr); r_,lim=E.true_radius(np.repeat(W,3),np.ones(len(W)*3,bool),sp,P); r_=r_[::3]; print(name,'limit %.2f'%lim,'| true: estimated  '+'  '.join('%.2f: %.2f'%(v,r_[tr==v].mean()) for v in np.unique(tr)),'| mean error above limit %.0f%%'%(100*np.mean(abs(r_/tr-1)[tr>=lim])))
