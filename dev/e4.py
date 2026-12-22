"""full program -> SWC -> score. usage: e4.py mode(auto|hand) cells_or_split out.json"""
import sys,os,json,time,contextlib,io,signal,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); sys.dont_write_bytecode=True
import h,e2e,swcheck; from t2 import prep; from common import *; from scipy.spatial import cKDTree
def splits():
    H=os.path.dirname(os.path.abspath(__file__)); S=json.load(open(os.path.join(H,'split.json'))); n=os.path.join(H,'new_test.json')
    if os.path.exists(n): S.update(json.load(open(n)))
    return S
def f(a):
    mode,c=a; t=time.time(); limit(400)
    try:
        import auto_dendrite as A, adaptive_engine as E
        p,q,sp,im,st,d=prep(c); del im; D=f'e2e/{mode}4'; os.makedirs(D,exist_ok=True); [os.remove(x) for x in glob.glob(f'{D}/{c}_auto*')]; sf=None
        if mode=='hand': sf=f'{D}/{c}_starter.traces'; e2e.write_starter(sf,st)
        b=io.StringIO()
        with contextlib.redirect_stdout(b): A.run(e2e.fn(c),sf,out=f'{D}/{c}_auto.traces',spacing=sp)
        e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); ps=np.c_[[E.smooth_tree(q,p[:,a_],2) for a_ in range(3)]].T; G=h.dens(ps[e],ps[q[e]]); tg=cKDTree(G); best=None; valid=True; fs=sorted(glob.glob(f'{D}/{c}_auto*.swc'))
        for fn in fs:
            ok,bad,n,ms,a=swcheck.check(fn); valid&=ok; P=a[:,6].astype(int)-1; X=a[:,2:5]; k=(P>0)&(a[:,1]==3)
            if k.sum()<20: continue
            R=a[0,5]+4; o=X[0]; A_=h.dens(X[k],X[P[k]]); A_=A_[np.linalg.norm(A_-o,axis=1)>R]; g=G[np.linalg.norm(G-o,axis=1)>R]; ka=P>0; AA=h.dens(X[ka],X[P[ka]])
            if len(A_)==0: continue
            da=tg.query(A_)[0]; dg=cKDTree(AA).query(g)[0]; F=lambda x:(lambda u,v:(u,v,2*u*v/(u+v+1e-9)))((da<=x).mean(),(dg<=x).mean()); r=dict(P=F(3)[0],R=F(3)[1],F=F(3)[2],F15=F(1.5)[2],F10=F(1.0)[2],ratio=(da<=3).sum()/max((dg<=3).sum(),1),axon=float(np.linalg.norm(X[(a[:,1]==2)]-X[P[a[:,1]==2]],axis=1).sum()),rmed=float(np.median(a[k,5])),file=fn)
            if best is None or r['F']>best['F']: best=r
        r=best; r.update(valid=bool(valid),n=len(fs)); r={k:(float(v) if isinstance(v,np.floating) else v) for k,v in r.items()}
    except Exception as ex: r=dict(P=0.,R=0.,F=0.,F15=0.,F10=0.,ratio=1.,axon=0.,rmed=0.,valid=False,n=0,err=repr(ex)[:160])
    r.update(cell=c,s=round(time.time()-t),gb=peak_gb()); return r
def summ(o,Q,S,keys=('tune','rtune')):
    for n in keys:
        for lab,cs in (('good',[c for c in S.get(n,[n]) if c in o and Q.get(c,0)>=.9]),('all',[c for c in S.get(n,[n]) if c in o])):
            if cs: print(n,lab,len(cs),' '.join('%s %.3f'%(k,np.mean([o[c][k] for c in cs])) for k in('P','R','F','F15','F10','ratio')),'medF %.3f'%np.median([o[c]['F'] for c in cs]),'valid',sum(o[c]['valid'] for c in cs),'axons',[(c,round(o[c]['axon'])) for c in cs if o[c]['axon']>0])
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    mode,sp,out=sys.argv[1:4]; S=splits(); cs=sum([S[k] if k in S else [k] for k in sp.split(',')],[]); o={r['cell']:r for r in json.load(open(out))} if os.path.exists(out) else {}
    with ProcessPoolExecutor(int(os.environ.get('TRACER_JOBS','2')),max_tasks_per_child=1) as ex:
        for r in ex.map(f,[(mode,c) for c in cs if c not in o]):
            o[r['cell']]=r; json.dump(list(o.values()),open(out,'w')); print('{cell} P {P:.2f} R {R:.2f} F {F:.3f} F1.5 {F15:.2f} ratio {ratio:.2f} axon {axon:.0f} r {rmed:.2f} cells {n} valid {valid} {s}s {gb}GB'.format(**r),r.get('err',''),flush=True)
    summ(o,{r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))},S,sp.split(','))
