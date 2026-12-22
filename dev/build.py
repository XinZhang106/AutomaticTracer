import sys,time,h,core,json,os,numpy as np
from t2 import prep,ev
from concurrent.futures import ProcessPoolExecutor
def f(c):
  if os.path.exists(f'cand/{c}.npz'): return c+' cached'
  try:
    p,q,sp,im,st,d=prep(c); P=dict(core.D); P['spacing']=(sp[2],sp[1],sp[0]); t=time.time(); C=core.candidates(im,[st['paths']],P)
    r=ev(C,np.ones(len(C['par']),bool),p,q,sp,d); cp=np.flatnonzero(C['capsule'])
    np.savez(f'cand/{c}.npz',par=C['par'],vox=C['vox'],um=C['um'],F=C['F'],shape=C['shape'],seeds=C['seeds'],cap=cp,others=np.array([[o[k] for k in 'xyzr'] for o in C['others']]),p=p,q=q,d=d,sp=sp,cal=[C['T'],C['I'],C['noise'],C['fgfrac']])
    return f"{c} {time.time()-t:.0f}s n {len(C['par'])} P {r['P']:.3f} R {r['R']:.3f} T/I {C['T']/C['I']:.3f} fg {C['fgfrac']:.4f}"
  except Exception as e: return c+' ERR '+repr(e)[:200]
if __name__=='__main__':
  S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); 
  with ProcessPoolExecutor(2,max_tasks_per_child=1) as ex:
    for r in ex.map(f,sum([S[k] for k in sys.argv[1].split(',')],[])): print(r,flush=True)
