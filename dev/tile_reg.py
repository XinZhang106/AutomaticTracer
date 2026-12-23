"""Find where each raw ScanImage tile sits in an existing stitch (x, y, z) and which channel is the cell.
One channel per cell; the best-matching tile is the anchor and the other tiles are searched only near where the
recorded stage positions put them."""
import tifffile,sys,glob,os,json,numpy as np,cv2
PAD=96; WIN=90; ZP=150
def raw_tiles(d):
    """raw ScanImage stacks of a mosaic: 16 bit, Z x C x Y x X, all the same frame size; movies (functional imaging
    of a small region, thousands of frames) and odd-sized files are left out."""
    out=[]
    for f in sorted(glob.glob(d+'/*.tif')+glob.glob(d+'/*/*.tif')):
        try:
            with tifffile.TiffFile(f) as t:
                s=t.series[0]
                if t.is_scanimage and s.dtype==np.int16 and s.ndim==4 and s.shape[0]<=400: out.append((f,s.shape[2:]))
        except Exception: pass
    if not out: return []
    sh=[x[1] for x in out]; mode=max(set(sh),key=sh.count); return [f for f,x in out if x==mode]
def stage(f):
    with tifffile.TiffFile(f) as t: m=(t.scanimage_metadata or {}).get('FrameData',{})
    p=m.get('SI.hMotors.motorPosition') or m.get('SI.hMotors.samplePosition') or m.get('SI.hMotors.axesPosition')
    return None if p is None else [float(x) for x in p[:3]]
def nz(a): a=a.astype(np.float32); a=a-a.mean(); return a/(np.linalg.norm(a)+1e-9)
def zfit(S,t,x0,y0):
    h,w=t.shape[1:]; ys=slice(max(y0,0),min(y0+h,S.shape[1])); xs=slice(max(x0,0),min(x0+w,S.shape[2]))
    A=np.stack([nz(t[i,ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0][::4,::4]).ravel() for i in range(t.shape[0])]); B=np.stack([nz(S[j,ys,xs][::4,::4]).ravel() for j in range(S.shape[0])])
    C=A@B.T; zb=(-2,0,0)
    for dz in range(-t.shape[0]+8,S.shape[0]-8):
        i=np.arange(max(0,-dz),min(t.shape[0],S.shape[0]-dz))
        if len(i)>=8:
            v=float(C[i,i+dz].mean())
            if v>zb[0]: zb=(v,dz,len(i))
    return zb
def hp(m):
    m=m.astype(np.float32); return cv2.GaussianBlur(m,(0,0),1.5)-cv2.GaussianBlur(m,(0,0),12)
def place_all(S,files,um_per_px):
    """-> {file: dict(ch,x0,y0,dz,xy_score,z_score,how,raw_med,...)}.  how: 'anchor', 'matched' (found in the old stitch
    near its stage position, in xy and z) or 'weak' (the old stitch has too little contrast there; refine_on_raw places it)."""
    Sm=hp(S.max(0)); Sp=cv2.copyMakeBorder(Sm,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=0.)
    mips={}; nch=None
    for f in files:
        T=tifffile.imread(f); mips[f]=np.stack([hp(T[:,k].max(0)) for k in range(T.shape[1])]); nch=T.shape[1] if nch is None else min(nch,T.shape[1]); del T
    sc=np.array([[float(cv2.minMaxLoc(cv2.matchTemplate(Sp,mips[f][k],cv2.TM_CCOEFF_NORMED))[1]) for f in files] for k in range(nch)])
    ch=int(np.argmax(np.sort(sc,axis=1)[:,-2:].mean(1)))
    maps={f:cv2.matchTemplate(Sp,mips[f][ch],cv2.TM_CCOEFF_NORMED) for f in files}; raw={f:tifffile.imread(f)[:,ch] for f in files}
    free={}
    for f in files: _,s,_,l=cv2.minMaxLoc(maps[f]); v,dz,n=zfit(S,raw[f],l[0]-PAD,l[1]-PAD); free[f]=(float(s),l,v,dz)
    fa=max(files,key=lambda f:free[f][0]+max(free[f][2],0)); sa,la,va,za=free[fa]; pos={f:stage(f) for f in files}; res=None
    for sx in (1,-1):
        for sy in (-1,1):
            r={}; tot=0
            for f in files:
                if f==fa: continue
                m=maps[f]
                if pos[f] is None or pos[fa] is None: s,l=free[f][:2]; r[f]=(s,l[0],l[1],True); tot+=s; continue
                px=int(round(la[0]+sx*(pos[f][0]-pos[fa][0])/um_per_px)); py=int(round(la[1]+sy*(pos[f][1]-pos[fa][1])/um_per_px))
                x1,x2=max(px-WIN,0),min(px+WIN+1,m.shape[1]); y1,y2=max(py-WIN,0),min(py+WIN+1,m.shape[0])
                if x2<=x1 or y2<=y1: r[f]=(0.,px,py,False); continue
                w=m[y1:y2,x1:x2]; k=np.unravel_index(int(np.argmax(w)),w.shape); s=float(w[k]); tot+=s
                r[f]=(s,x1+k[1],y1+k[0],True) if s>=0.35 else (s,px,py,False)
            if res is None or tot>res[0]: res=(tot,r,(sx,sy))
    out={fa:dict(ch=ch,x0=int(la[0]-PAD),y0=int(la[1]-PAD),dz=int(za),xy_score=round(sa,3),z_score=round(va,3),how='anchor')}
    for f in files:
        if f==fa: continue
        s,x,y,found=res[1][f]; x0,y0=int(x-PAD),int(y-PAD); v,dz,n=zfit(S,raw[f],x0,y0); good=found and s>=0.5 and v>=0.3
        if not good:
            dz=za if pos[f] is None or pos[fa] is None else int(round(za-(pos[f][2]-pos[fa][2])/0.5))
        out[f]=dict(ch=ch,x0=x0,y0=y0,dz=int(dz),xy_score=round(s,3),z_score=round(v,3),how='matched' if good else 'weak',xy_found=bool(found))
    for f in files: out[f].update(signs=list(res[2]),raw_med=float(np.median(raw[f])),stage=pos[f],shape=list(raw[f].shape))
    return out
def refine_on_raw(files,reg,shape,um_per_px):
    """Tiles the old stitch could not place ('weak') are registered against the raw tiles already placed (xy then z)."""
    sure=[f for f in files if reg[f]['how'] in ('anchor','matched')]; todo=[f for f in files if f not in sure]
    if not todo or not sure: return reg
    Z,Y,X=shape; ch=reg[files[0]]['ch']; R=np.zeros((Z+2*ZP,Y+2*PAD,X+2*PAD),np.float32); D=np.zeros(R.shape[1:],bool)
    def put(f):
        r=reg[f]; t=tifffile.imread(f)[:,ch].astype(np.float32)-r['raw_med']; z0,y0,x0=r['dz']+ZP,r['y0']+PAD,r['x0']+PAD; h,w=t.shape[1:]
        zs=slice(max(z0,0),min(z0+t.shape[0],R.shape[0])); ys=slice(max(y0,0),min(y0+h,R.shape[1])); xs=slice(max(x0,0),min(x0+w,R.shape[2]))
        if zs.stop>zs.start and ys.stop>ys.start and xs.stop>xs.start:
            R[zs,ys,xs]=np.maximum(R[zs,ys,xs],t[zs.start-z0:zs.stop-z0,ys.start-y0:ys.stop-y0,xs.start-x0:xs.stop-x0]); D[ys,xs]=True
    def score(Rm,Tm,x,y,st):
        h,w=Tm.shape
        if x<0 or y<0 or y+h>Rm.shape[0] or x+w>Rm.shape[1]: return -2
        m=D[y:y+h,x:x+w][::st,::st]
        if m.sum()<1500//(st*st): return -2
        return float((nz(Rm[y:y+h,x:x+w][::st,::st][m])*nz(Tm[::st,::st][m])).sum())
    for f in sure: put(f)
    while todo:
        # next: the tile whose guessed footprint overlaps the placed ones most
        def ovl(f):
            r=reg[f]; y,x=max(r['y0']+PAD,0),max(r['x0']+PAD,0); return D[y:y+512,x:x+512].sum()
        f=max(todo,key=ovl); todo.remove(f)
        r=reg[f]; t=tifffile.imread(f)[:,ch].astype(np.float32)-r['raw_med']; h,w=t.shape[1:]; Rm=hp(R.max(0)); Tm=hp(t.max(0))
        W=12 if r.get('xy_found') else WIN; gx,gy=r['x0']+PAD,r['y0']+PAD; best=(-2,gx,gy)
        for dy in range(-W,W+1,3):
            for dx in range(-W,W+1,3):
                v=score(Rm,Tm,gx+dx,gy+dy,3)
                if v>best[0]: best=(v,gx+dx,gy+dy)
        cx,cy=best[1],best[2]
        for dy in range(-2,3):
            for dx in range(-2,3):
                v=score(Rm,Tm,cx+dx,cy+dy,1)
                if v>best[0] or (dx==0 and dy==0 and v>-2 and best[0]<=1 and False): best=(v,cx+dx,cy+dy)
        v=score(Rm,Tm,best[1],best[2],1); x,y=best[1],best[2]; ys=slice(max(y,0),min(y+h,R.shape[1])); xs=slice(max(x,0),min(x+w,R.shape[2])); m=D[ys,xs]
        if v>0.3 and m.sum()>=1500:
            tt=t[:,ys.start-y:ys.stop-y,xs.start-x:xs.stop-x][:,m][:,::3]; A=np.stack([nz(a) for a in tt]); B=np.stack([nz(b) for b in R[:,ys,xs][:,m][:,::3]]); C=A@B.T; zb=(-2,r['dz'])
            for dz in range(-t.shape[0]+8,R.shape[0]-8):
                i=np.arange(max(0,-dz),min(t.shape[0],R.shape[0]-dz))
                if len(i)>=8:
                    q=float(C[i,i+dz].mean())
                    if q>zb[0]: zb=(q,dz-ZP)
            r.update(x0=int(x-PAD),y0=int(y-PAD),dz=int(zb[1]),how='raw-neighbour',nb_xy=round(v,3),nb_z=round(zb[0],3))
        else: r.update(how='stage',nb_xy=round(v,3))
        put(f)
    return reg
def overlap_check(files,reg):
    """raw tile against raw tile where they overlap in the rebuilt frame: correlation of the two (3D, subsampled). -> {file: WORST r over its xy neighbours; -1 if they share no depth}"""
    T={f:tifffile.imread(f)[:,reg[f]['ch']] for f in files}; best={f:None for f in files}; npair={f:0 for f in files}
    for i,f in enumerate(files):
        for g in files[i+1:]:
            a,b=reg[f],reg[g]; lo=[max(a[k],b[k]) for k in ('dz','y0','x0')]; hi=[min(a[k]+T[f].shape[j],b[k]+T[g].shape[j]) for j,k in enumerate(('dz','y0','x0'))]
            if min(hi[1]-lo[1],hi[2]-lo[2])<12: continue
            for q in (f,g): npair[q]+=1
            if hi[0]-lo[0]<8:
                for q in (f,g): best[q]=-1. if best[q] is None else min(best[q],-1.)
                continue
            A=T[f][lo[0]-a['dz']:hi[0]-a['dz'],lo[1]-a['y0']:hi[1]-a['y0'],lo[2]-a['x0']:hi[2]-a['x0']][::2,::2,::2].astype(np.float32); B=T[g][lo[0]-b['dz']:hi[0]-b['dz'],lo[1]-b['y0']:hi[1]-b['y0'],lo[2]-b['x0']:hi[2]-b['x0']][::2,::2,::2].astype(np.float32)
            from scipy.ndimage import gaussian_filter as G
            r=float((nz(G(A,1))*nz(G(B,1))).sum())
            for q in (f,g): best[q]=r if best[q] is None else min(best[q],r)
    return best
