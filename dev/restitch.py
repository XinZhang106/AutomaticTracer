"""Rebuild a stitched amacrine image from its raw ScanImage tiles on ONE intensity scale, in the frame of the old
stitch (so the human trace still fits).   python restitch.py OUTDIR CELL[,CELL...]
Each raw tile: subtract its own dark level (median), no gain change, add a fixed pedestal; overlaps are a
distance-to-edge weighted mean; voxels no tile covers stay 0. Reads the share, writes only to OUTDIR.
'ok' in the report: every tile either matched the old stitch (xy score >= 0.6) or agrees with a neighbouring raw
tile where they overlap (r >= 0.4), and no pair of overlapping raw tiles disagrees. (The old stitch's nonzero
fraction is reported but not used: many old images have zeros inside the covered area.)"""
import sys,os,json,numpy as np,tifffile,multiprocessing as mp
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
PED=1000.
def build(a):
    out,c=a; import tile_reg as R, common
    try:
        d=os.path.join(common.folder('done'),c); S=tifffile.imread(common.image_file(c)); fs=R.raw_tiles(d)
        if len(fs)<2: return dict(cell=c,ok=False,err='fewer than 2 raw tiles (%d)'%len(fs))
        Z,Y,X=S.shape; num=np.zeros(S.shape,np.float32); den=np.zeros(S.shape,np.float32); reg=R.place_all(S,fs,common.swc(c)[3][0]); reg=R.refine_on_raw(fs,reg,S.shape,common.swc(c)[3][0]); ov=R.overlap_check(fs,reg)
        for f in fs: reg[f]['overlap_r']=None if ov[f] is None else round(ov[f],3)
        for f in fs:
            r=reg[f]; t=tifffile.imread(f)[:,r['ch']].astype(np.float32)-r['raw_med']+PED
            h,w=t.shape[1:]; wy=np.minimum(np.arange(h)+1,h-np.arange(h)); wx=np.minimum(np.arange(w)+1,w-np.arange(w)); W=np.minimum.outer(wy,wx).astype(np.float32)
            z0,y0,x0=r['dz'],r['y0'],r['x0']
            zs=slice(max(z0,0),min(z0+t.shape[0],Z)); ys=slice(max(y0,0),min(y0+h,Y)); xs=slice(max(x0,0),min(x0+w,X))
            if zs.stop<=zs.start or ys.stop<=ys.start or xs.stop<=xs.start: continue
            tt=t[zs.start-z0:zs.stop-z0,ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0]; ww=W[ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0]
            num[zs,ys,xs]+=tt*ww; den[zs,ys,xs]+=ww
        o=np.where(den>0,np.clip(num/np.maximum(den,1e-6),1,65535),0).astype(np.uint16)
        from scipy.ndimage import distance_transform_edt as edt
        for z in range(Z):  # uncovered slivers up to 6 px wide (tile ends 1-2 px short of the old frame) take the nearest value: a thin zero strip reads as a line
            m=o[z]==0
            if m.any() and not m.all():
                dd,ii=edt(m,return_indices=True); k=m&(dd<=6); o[z][k]=o[z][ii[0][k],ii[1][k]]
        os.makedirs(out,exist_ok=True); tifffile.imwrite(os.path.join(out,c+'_cell.tif'),o,compression='zlib')
        sc=min(v['xy_score'] for v in reg.values()); cov=float((den>0).mean()); old=float((S>0).mean())
        good=all((v['how']!='stage' and v['xy_score']>=0.6) or (v['overlap_r'] or 0)>=0.4 for v in reg.values())
        ovs=[v['overlap_r'] for v in reg.values() if v['overlap_r'] is not None]
        return dict(cell=c,ok=bool(good and (min(ovs)>=0.4 if ovs else True)),stage_placed=sum(v['how']=='stage' for v in reg.values()),min_overlap_r=min([v['overlap_r'] for v in reg.values() if v['overlap_r'] is not None],default=None),tiles=len(fs),covered=round(cov,3),old_nonzero=round(old,3),min_xy_score=sc,min_z_score=min(v['z_score'] for v in reg.values()),reg={os.path.basename(k):v for k,v in reg.items()})
    except Exception as e:
        import traceback; return dict(cell=c,ok=False,err=repr(e)+traceback.format_exc()[-300:])
if __name__=='__main__':
    out,cs=sys.argv[1],sys.argv[2].split(','); res=[]; os.makedirs(out,exist_ok=True)
    with mp.Pool(int(os.environ.get('TRACER_JOBS','4')),maxtasksperchild=1) as p:
        for r in p.imap_unordered(build,[(out,c) for c in cs]):
            res.append(r); json.dump(res,open(os.path.join(out,'restitch.json'),'w'),indent=1); print({k:v for k,v in r.items() if k!='reg'},flush=True)
