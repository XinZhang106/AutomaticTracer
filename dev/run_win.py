"""Windows driver for dev/qc.py and dev/e4.py: same functions, but multiprocessing.Pool instead of ProcessPoolExecutor(max_tasks_per_child),
which stalled here (python 3.13, Windows). usage (from dev/): python run_win.py qc SPLITS | e4 MODE SPLITS OUT.json"""
import sys,os,json,multiprocessing as mp
D=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,D)
def qf(c):
    import qc
    try: return qc.f(c)
    except Exception as ex: return dict(cell=c,err=repr(ex)[:200])
def ef(a):
    import e4; return e4.f(a)
if __name__=='__main__':
    import e4,numpy as np; S=e4.splits(); J=int(os.environ.get('TRACER_JOBS','2'))
    if sys.argv[1]=='qc':
        F=os.path.join(D,'qc.json'); Q={r['cell']:r for r in json.load(open(F))}; cs=[c for c in sum([S.get(k,[k]) for k in sys.argv[2].split(',')],[]) if c not in Q]
        with mp.Pool(J,maxtasksperchild=1) as p:
            for r in p.imap(qf,cs):
                if 'err' in r: print(r,flush=True); continue
                Q[r['cell']]=r; print(r['cell'],'visible %.2f'%r['visible'],flush=True); json.dump(list(Q.values()),open(F,'w'))
    else:
        mode,sp,out=sys.argv[2:5]; cs=sum([S[k] if k in S else [k] for k in sp.split(',')],[]); o={r['cell']:r for r in json.load(open(out))} if os.path.exists(out) else {}
        with mp.Pool(J,maxtasksperchild=1) as p:
            for r in p.imap(ef,[(mode,c) for c in cs if c not in o]):
                o[r['cell']]=r; json.dump(list(o.values()),open(out,'w')); print('{cell} P {P:.2f} R {R:.2f} F {F:.3f} F1.5 {F15:.2f} ratio {ratio:.2f} axon {axon:.0f} r {rmed:.2f} cells {n} valid {valid} {s}s'.format(**r),r.get('err',''),flush=True)
        e4.summ(o,{r['cell']:r['visible'] for r in json.load(open(os.path.join(D,'qc.json')))},S,sp.split(','))
