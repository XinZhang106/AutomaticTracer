"""Score the tracer on re-stitched images (restitch.py):  python try_rs.py RSDIR CELLS out.json"""
import sys,os,json,multiprocessing as mp
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
def ef(a):
    rs,c=a; import common; f0=common.image_file
    common.image_file=lambda x: (os.path.join(rs,x+'_cell.tif') if os.path.exists(os.path.join(rs,x+'_cell.tif')) else f0(x))
    import e4, adaptive_engine as E; E.DEFAULTS.update(json.loads(os.environ.get('TRACER_P','{}')))   # TRACER_P='{"pass_by": false}' to try parameters
    v=os.environ.get('TRACER_V','rs'); os.makedirs(f'e2e/{v}4',exist_ok=True); return e4.f((v,c))
if __name__=='__main__':
    rs,cells,out=sys.argv[1:4]; rs=os.path.abspath(rs); o=[]
    with mp.Pool(int(os.environ.get('TRACER_JOBS','6')),maxtasksperchild=1) as p:
        for r in p.imap(ef,[(rs,c) for c in cells.split(',')]):
            o.append(r); json.dump(o,open(out,'w')); print('rs {cell} P {P:.2f} R {R:.2f} F {F:.3f} ratio {ratio:.2f} cells {n} {s}s'.format(**r),r.get('err',''),flush=True)
