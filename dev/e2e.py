"""end-to-end through files: write starter.traces, run the released script, read the output, score. usage: engine split out.json"""
import sys,os,json,time,resource,contextlib,io,signal,numpy as np
sys.path.insert(0,'/home/claude/automatictracer/auto_dendrite'); sys.dont_write_bytecode=True
import h; from t2 import prep; from common import *; from scipy.spatial import cKDTree
def fn(c): return (f'{B}/{WH[c]}/{c}/{c}'+('_cell.tif' if WH[c]=='Confocal' else '.tif')) if c in WH else f'{B}/done/{c}/{c}_cell.tif'
def write_starter(f,st):
    import gzip; o=['<?xml version="1.0" encoding="UTF-8"?>','<tracings>','<samplespacing x="%r" y="%r" z="%r" units="um"/>'%st['spacing'],'<imagesize width="%d" height="%d" depth="%d"/>'%st['size']]
    for q in st['paths']:
        o.append('<path id="%s" swctype="%s"%s>'%(q['id'],q['swctype'],q.get('extra',''))); o+=['<point x="%d" y="%d" z="%d"/>'%tuple(np.round(v).astype(int)) for v in q['pts']]; o.append('</path>')
    o.append('</tracings>\n'); gzip.open(f,'wb').write('\n'.join(o).encode())
def score_file(out,p,q,d,sp,cap):
    import auto_dendrite as A
    T=A.read_traces(out); S=np.array(sp); sd=[x for x in T['paths'] if x['swctype']!='1']; return T,sd
def f(a):
    eng,c=a; t=time.time(); signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('over 300 s'))); signal.alarm(300)
    try:
        import auto_dendrite as A
        p,q,sp,im,st,d=prep(c); D=f'e2e/{eng}'; os.makedirs(D,exist_ok=True); sf=f'{D}/{c}_starter.traces'; write_starter(sf,st); out=f'{D}/{c}_auto.traces'
        if os.path.exists(out): os.remove(out)
        n=len(st['paths']); shape=im.shape; del im; b=io.StringIO()
        with contextlib.redirect_stdout(b): A.run(fn(c),sf,out=out,engine=eng)
        T=A.read_traces(out); S=np.array(sp); new=T['paths'][n:]; dn=[x['pts']*S for x in new]
        AA=np.vstack([h.dens(x[:-1],x[1:]) for x in dn]) if dn else np.zeros((0,3)); st_=np.vstack([h.dens(x['pts'][:-1]*S,x['pts'][1:]*S) for x in T['paths'][1:n]])
        e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=h.dens(p[e],p[q[e]]); m=e&(d>h.RS); Gn=h.dens(p[m],p[q[m]])
        da=cKDTree(G).query(AA)[0] if len(AA) else np.array([99.]); dg=cKDTree(np.vstack([AA,st_])).query(Gn)[0]; P=(da<=3).mean(); R=(dg<=3).mean()
        P15=(da<=1.5).mean();R15=(dg<=1.5).mean(); r=dict(P=P,R=R,F=2*P*R/max(P+R,1e-9),P15=P15,R15=R15,Lauto=len(AA)*.5,Lhum=len(Gn)*.5,others=b.getvalue().count('other bright'))
        r={k:float(v) for k,v in r.items()}
    except Exception as ex: r=dict(P=0.,R=0.,F=0.,P15=0.,R15=0.,err=repr(ex)[:120])
    r.update(cell=c,s=round(time.time()-t),gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1)); return r
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    eng,sp,out=sys.argv[1:4]; S=json.load(open('split.json')); cs=S[sp] if sp in S else sp.split(','); done={r['cell']:r for r in json.load(open(out))} if os.path.exists(out) else {}
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as ex:
        for r in ex.map(f,[(eng,c) for c in cs if c not in done]):
            done[r['cell']]=r; json.dump(list(done.values()),open(out,'w')); print(eng,'{cell} P {P:.3f} R {R:.3f} F {F:.3f} {s}s {gb}GB'.format(**r),r.get('err',''),flush=True)
    F=[done[c]['F'] for c in cs]; print('==',eng,sp,'mean F %.3f median %.3f'%(np.mean(F),np.median(F)))
