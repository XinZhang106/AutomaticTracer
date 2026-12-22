import os,sys
import json,sys,numpy as np,cv2; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite'))
import h,ovf; from common import *; from scipy.spatial import cKDTree; from scipy import ndimage as ndi; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; R={r['cell']:r for f in('test2_ad_a.json','test2_ad_r.json') for r in json.load(open(f))}
cs=[c for c in R if Q[c]>=.9 and R[c].get('others',0)==0]; out=[]
for c in cs:
    p,q,sp,im,st,d,k,v,sd=ovf.load(c); S=np.array(sp); um=lambda i:np.stack(np.unravel_index(np.array(i),im.shape)[::-1],1)*S
    K,V=um(k),um(v); G=h.dens(p[q>=0],p[q[q>=0]]); far=cKDTree(G).query(K)[0]>4
    ids={a:i for i,a in enumerate(k)}; e=[(i,ids[b]) for i,b in enumerate(v) if b in ids and far[i] and far[ids[b]]]
    if not e: continue
    e=np.array(e); n,l=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(k),)*2),False); a=im.astype(np.float32); a-=np.median(a.reshape(len(a),-1),1)[:,None,None]; a=ndi.gaussian_filter(a,[.5/sp[2],.45/sp[1],.45/sp[0]]); L=np.linalg.norm(K-V,axis=1)
    vx=lambda P,dx=0,dy=0:a[tuple(np.clip(np.round(P[:,::-1]/S[::-1]).astype(int)+[0,dy,dx],0,np.array(a.shape)-1).T)]; r=int(4/sp[0]); on=vx(K); ring=np.median([vx(K,int(r*np.cos(t)),int(r*np.sin(t))) for t in np.arange(0,6.28,.52)],0); con=(on-ring)/(abs(on)+abs(ring)+1e-6)
    for j in np.unique(l[far]):
        w=(l==j)&far
        if L[w].sum()>25: out.append((L[w].sum(),float(np.median(con[w])),c,K[w].mean(0).round(1).tolist(),np.ptp(K[w],axis=0).round().tolist()))
out.sort(key=lambda t:-t[0]*max(t[1]-.5,0)); json.dump([list(map(lambda x:float(x) if isinstance(x,np.floating) else x,o)) for o in out],open('extra.json','w'))
for o in out[:16]: print('%s extra %.0f um contrast %.2f at %s size %s'%(o[2],o[0],o[1],o[3],o[4]))
