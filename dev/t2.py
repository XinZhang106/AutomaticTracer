import sys,time,h,core,json,numpy as np
from common import *
from common import root
from scipy.spatial import cKDTree
def reroot(c,p,q,sp,im):
  # human files do not always start at the soma: move the root to the brightest thick body on the trace when it is much brighter
  from scipy import ndimage as ndi
  r=root(c,p,q); s=ndi.uniform_filter(im.astype(np.float32),[max(1,int(4/sp[2])),int(6/sp[1]),int(6/sp[0])]); s-=np.median(s); v=np.minimum(np.round(p/np.array(sp)).astype(int),np.array(im.shape[::-1])-1); I=s[v[:,2],v[:,1],v[:,0]]
  near=np.linalg.norm(p-p[r],axis=1)<12; b=int(np.argmax(I))
  if I[b]<2*max(I[near].max(),1e-6): return q,r,False
  q=q.copy(); u=b; prev=-1
  while u>=0: nx=q[u]; q[u]=prev; prev=u; u=nx
  return q,b,True
def prep(c):
  p,q,_,sp=swc(c); im=img(c); q,r,ch=reroot(c,p,q,sp,im); st,d=h.starter_from(p,q,sp,im.shape[::-1],r)
  if ch: print(c,'re-rooted',p[r].round(),flush=True)
  return p,q,sp,im,st,d
def ev(C,keep,p,q,sp,d):
  k=np.where(keep&(C['par']>=0))[0]; P={int(C['vox'][i]):int(C['vox'][C['par'][i]]) for i in k}
  return h.evaluate(P,set(map(int,C['seeds'])),C['shape'],sp,p,q,d,C['capsule'])
if __name__=='__main__':
  for c in sys.argv[1].split(','):
    p,q,sp,im,st,d=prep(c); P=dict(b_,**{}) if False else dict(core.D); P['spacing']=(sp[2],sp[1],sp[0]); t=time.time(); C=core.candidates(im,[st['paths']],P); t1=time.time()-t
    r=ev(C,np.ones(len(C['par']),bool),p,q,sp,d); print(c,round(t1,1),'s nodes',len(C['par']),'T/I %.3f noise/I %.4f fg %.4f'%(C['T']/C['I'],C['noise']/C['I'],C['fgfrac']),{k:round(v,3) for k,v in r.items() if k in('P','R','F','P15','R15')},flush=True)
