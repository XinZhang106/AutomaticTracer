import sys,os,json,multiprocessing as mp
H=os.path.dirname(os.path.abspath(__file__)); D=H; sys.path.insert(0,H)
def ef(a):
    variant,c=a; import e4, adaptive_engine as E, mosaic, common
    sp=common.swc(c)[3]; norm=variant=='bgn'; info={}
    F0=E.flatten_background; E.flatten_background=(lambda img: F0(mosaic.equalise_tiles(img,sp[0],info=info))) if variant=='eq' else (lambda img: mosaic.flatten_local2(img,sp[0],info=info)) if variant=='v2' else (lambda img: mosaic.flatten_local(img,sp[0],norm=norm))
    os.makedirs(f'e2e/{variant}4',exist_ok=True); r=e4.f((variant,c)); r.update(info); return r
if __name__=='__main__':
    variant,cells,out=sys.argv[1:4]; cs=cells.split(','); o={}
    with mp.Pool(int(os.environ.get('TRACER_JOBS','6')),maxtasksperchild=1) as p:
        for r in p.imap(ef,[(variant,c) for c in cs]):
            o[r['cell']]=r; json.dump(list(o.values()),open(out,'w')); print(variant,'{cell} P {P:.2f} R {R:.2f} F {F:.3f} ratio {ratio:.2f} cells {n} {s}s'.format(**r),'seam %.4f tiles %d'%(r.get('seam_frac',-1),r.get('tiles',1)),r.get('err',''),flush=True)
