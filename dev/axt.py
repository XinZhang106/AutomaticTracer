import sys,os,json,numpy as np,contextlib,io; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite'))
import ovf,h,e2e,auto_dendrite as A,adaptive_engine as E; from common import *; from scipy.spatial import cKDTree
for c in ['032615Bc6','061417Bc3','081716Bc2']:
    p,q,sp,im,st,d,k,v,sd=ovf.load(c); S=np.array(sp); um=lambda i:np.stack(np.unravel_index(np.array(i),im.shape)[::-1],1)*S
    G=h.dens(p[q>=0],p[q[q>=0]]); pa=dict(zip(k,v)); K=um(k); far=cKDTree(G).query(K)[0]>4; x=json.load(open('extra.json')); cen=[o for o in x if o[2]==c][0]
    # axon path = longest chain of the auto trace through the extra component: walk back from its farthest tip
    root=um(sd).mean(0); f=np.where(far&(np.abs(K-np.array(cen[3])).max(1)<120))[0]; t=k[f[np.argmax(np.linalg.norm(K[f]-root,axis=1))]]; ch=[t]
    while ch[-1] in pa: ch.append(pa[ch[-1]])
    P=um(ch); ax=(P[cKDTree(G).query(P)[0]>4]/S); 
    st2=dict(st,paths=st['paths']+[dict(id='900',swctype='2',pts=ax)]); os.makedirs('e2e/axon',exist_ok=True); sf=f'e2e/axon/{c}_s.traces'; e2e.write_starter(sf,st2); o=f'e2e/axon/{c}.traces'
    if os.path.exists(o): os.remove(o)
    with contextlib.redirect_stdout(io.StringIO()): A.run(e2e.fn(c),sf,out=o)
    def sc(f):
        W=np.vstack([h.dens(x['pts'][:-1]*S,x['pts'][1:]*S) for x in A.read_traces(f)['paths'][len(st['paths']):]]); m=(q>=0)&(d>25)&(np.linalg.norm(p-p[q],axis=1)<8); s2=np.vstack([h.dens(x['pts'][:-1]*S,x['pts'][1:]*S) for x in st['paths'][1:]]); Gn=h.dens(p[m],p[q[m]]); a=(cKDTree(G).query(W)[0]<=3).mean(); r=(cKDTree(np.vstack([W,s2])).query(Gn)[0]<=3).mean(); return 'P %.3f R %.3f F %.3f'%(a,r,2*a*r/(a+r)), 'on axon %.0f um'%((cKDTree(ax*S).query(W)[0]<2).sum()/2)
    print(c,'axon %.0f um'%(np.linalg.norm(np.diff(ax*S,axis=0),axis=1).sum()),'| untagged',*sc(f'e2e/adaptive/{c}_auto.traces'),'| tagged',*sc(o),flush=True)
