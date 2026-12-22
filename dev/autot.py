"""candidates + model from automatically found somata: how good is it, before cleanup?"""
import sys,json,time,numpy as np,pickle,os; import post,h; E=post.E; from t2 import prep; from common import *; from concurrent.futures import ProcessPoolExecutor
def f(c):
    t=time.time(); os.makedirs('acand',exist_ok=True); fn=f'acand/{c}.npz'
    try:
        p,q,sp,im,st,d=prep(c); P=dict(E.DEFAULTS); P['spacing']=(sp[2],sp[1],sp[0]); L=[]; C=E.candidates(im,None,[],P,log=L.append)
        np.savez(fn,par=C['par'],vox=C['vox'],um=C['um'],F=C['F'],lab=C['lab'],shape=C['shape'],body=json.dumps(C['body']),others=json.dumps(C['others']),p=p,q=q,d=d,sp=sp,TI=[C['T'],C['I'],C['noise']]); return c,len(C['body']),len(C['others']),len(C['par']),round(C['T']/C['I'],3),round(time.time()-t)
    except Exception as e: return c,repr(e)[:150]
if __name__=='__main__':
    S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); cs=sum([S[k] for k in sys.argv[1].split(',')],[]); cs=[c for c in cs if not os.path.exists(f'acand/{c}.npz')]
    with ProcessPoolExecutor(2,max_tasks_per_child=1) as ex:
        for r in ex.map(f,cs): print(*r,flush=True)
