"""Harness: build a starter from a human trace, run a tracer module, score. usage: h.py module split out.json [json params]"""
import sys,json,time,importlib.util,resource,os,contextlib,io
from common import *
from common import root
from scipy.spatial import cKDTree
RS=25.0
def starter_from(p,q,sp,size,rt=None):
    """soma = nodes within 4 um path distance of root; starter dendrites = nodes within RS um path distance"""
    n=len(p); ch=[[] for _ in range(n)]; root=int(np.where(q<0)[0][0]) if rt is None else rt
    for i in range(n):
        if q[i]>=0: ch[q[i]].append(i)
    d=np.full(n,1e6); d[root]=0; order=[root]
    for u in order:
        for c in ch[u]: d[c]=d[u]+np.linalg.norm(p[c]-p[u]); order.append(c)
    sub=np.zeros(n)
    for u in reversed(order):
        for c in ch[u]: sub[u]=max(sub[u],sub[c]+d[c]-d[u])
    vox=p/np.array(sp); paths=[]; st=[(root,None)]
    pid=0
    def walk(u0,c,lim):
        s=[u0] if u0 is not None else []; u=c; side=[]
        while True:
            s.append(u); k=[x for x in ch[u] if d[x]<=lim]
            if not k: return s,side
            k.sort(key=lambda x:-sub[x]); side+= [(u,x) for x in k[1:]]; u=k[0]
    s,_=walk(None,root,4.0)
    if len(s)<2: s=[root,ch[root][0]]
    paths.append(dict(id='1',swctype='1',pts=vox[s]))
    main,todo=walk(None,root,RS); paths.append(dict(id='2',swctype='3',pts=vox[main]))
    while todo:
        a,b=todo.pop(); s,sd=walk(a,b,RS); todo+=sd; paths.append(dict(id=str(len(paths)+1),swctype='3',pts=vox[s]))
    return dict(spacing=tuple(sp),units='um',size=size,paths=paths,header=''),d
def dens(P,Q,step=.5):
    out=[]
    for a,b in zip(P,Q):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/step))); out.append(a+np.linspace(0,1,n,endpoint=False)[:,None]*(b-a))
    return np.vstack(out) if out else np.zeros((0,3))
def evaluate(par,seedset,shape,sp,p,q,d,capsule,tol=3.0):
    """'new' score: everything except the starter given to the tracer (path dist<=RS)."""
    S=np.array(sp)
    def um(i): z,y,x=np.unravel_index(np.asarray(i,np.int64),shape); return np.c_[x,y,z]*S
    k=np.array(list(par.keys())); A=dens(um(k),um(np.array(list(par.values())))) if len(k) else np.zeros((0,3))
    e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=dens(p[e],p[q[e]]); n=e&(d>RS); Gn=dens(p[n],p[q[n]]); St=um(list(seedset))
    if len(A)==0: return dict(P=0,R=0,F=0,Rall=0,Fall=0,P15=0,R15=0,La=0,Lh=len(Gn)*.5)
    da=cKDTree(G).query(A)[0]; dg=cKDTree(np.vstack([A,St])).query(Gn)[0]
    v=np.round(G/S).astype(int); v=np.minimum(v,np.array(shape[::-1])-1); out=~capsule[v[:,2],v[:,1],v[:,0]]
    dga=cKDTree(np.vstack([A,St])).query(G[out])[0]; daa=np.r_[da,np.zeros(len(St))]
    f=lambda a,b:2*a*b/max(a+b,1e-9); P=(da<=tol).mean(); R=(dg<=tol).mean(); Ra=(dga<=tol).mean(); Pa=(daa<=tol).mean()
    r=dict(P=P,R=R,F=f(P,R),Pall=Pa,Rall=Ra,Fall=f(Pa,Ra),P15=(da<=1.5).mean(),R15=(dg<=1.5).mean(),La=len(A)*.5,Lh=len(Gn)*.5)
    return {k:float(x) for k,x in r.items()}
def load(mod):
    import importlib
    sys.dont_write_bytecode=True; sys.path.insert(0,os.path.dirname(os.path.abspath(mod))); return importlib.import_module(os.path.basename(mod)[:-3])
def runcell(a):
    mod,c,prm,save=a; t=time.time()
    import signal
    def al(*_): raise TimeoutError('over time limit')
    signal.signal(signal.SIGALRM,al); signal.alarm(int(os.environ.get('LIM','240')))
    try:
        m=load(mod); p,q,_,sp=swc(c); im=img(c); st,d=starter_from(p,q,sp,im.shape[::-1],root(c,p,q))
        P=dict(m.DEFAULTS); P.update(prm); P['spacing']=(sp[2],sp[1],sp[0])
        with contextlib.redirect_stdout(io.StringIO()):
            if hasattr(m,'trace_volume'): par,T=m.trace_volume(im,st,P)
            else:
                nm=m.preprocess(im,P); T=m.trace(nm,st,P); par=m.prune(T,nm,P)
        r=evaluate(par,T['seedset'],T['shape'],sp,p,q,d,T['capsule'])
        if save: np.savez_compressed(f'{save}/{c}.npz',k=np.array(list(par.keys()),np.int64),v=np.array(list(par.values()),np.int64),seeds=np.array(sorted(T['seedset']),np.int64),shape=T['shape'])
    except Exception as e: r=dict(P=0,R=0,F=0,Fall=0,P15=0,R15=0,err=repr(e)[:160])
    r.update(cell=c,s=round(time.time()-t),gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1)); return r
SPL=json.load(open('/home/claude/work/split.json'))
def go(mod,split,out,prm={},save=None,quiet=False,nw=2):
    from concurrent.futures import ProcessPoolExecutor
    cs=SPL[split] if isinstance(split,str) else split; res=[]
    if save: os.makedirs(save,exist_ok=True)
    with ProcessPoolExecutor(nw,max_tasks_per_child=1) as ex:
        for r in ex.map(runcell,[(mod,c,prm,save) for c in cs]):
            res.append(r); r.setdefault('err','')
            if not quiet: print('{cell} P {P:.3f} R {R:.3f} F {F:.3f} | all F {Fall:.3f} | 1.5um {P15:.2f}/{R15:.2f} | {s}s {gb}GB'.format(**r),r.get('err',''),flush=True)
    if out: json.dump(res,open(out,'w'))
    m=lambda k:np.mean([r[k] for r in res])
    print(f"== {os.path.basename(mod)} {split if isinstance(split,str) else len(cs)} {prm} mean P {m('P'):.3f} R {m('R'):.3f} F {m('F'):.3f} medF {np.median([r['F'] for r in res]):.3f} Fall {m('Fall'):.3f} minF {min(r['F'] for r in res):.2f}",flush=True)
    return res
if __name__=='__main__': go(sys.argv[1],sys.argv[2],sys.argv[3],json.loads(sys.argv[4]) if len(sys.argv)>4 else {},sys.argv[5] if len(sys.argv)>5 else None)
