"""List cells on the server that were never used, and pick a fresh test set BEFORE looking at any result.
usage: python pick_new.py N_AMACRINE N_RGC [seed]      -> writes new_test.json {"newac": [...], "newrgc": [...]}
Then:  python qc.py newac,newrgc ;  python e4.py auto newac,newrgc new_auto.json"""
import os,sys,json,random,re,gzip,tifffile
from concurrent.futures import ThreadPoolExecutor
from common import folder
H=os.path.dirname(os.path.abspath(__file__)); S=json.load(open(os.path.join(H,'split.json'))); used=set(sum((v for k,v in S.items() if k in('tune','test','rtune','rtest')),[]))
def check(a):
    k,c=a; d=os.path.join(folder(k),c)
    try:
        f=os.listdir(d); im=c+'_cell.tif' if c+'_cell.tif' in f else c+'.tif'
        if im not in f or c in used: return
        if not 15e6<os.path.getsize(os.path.join(d,im))<400e6: return
        if k=='done': return (k,c) if sum(x.endswith('.swc') for x in f)==1 else None
        if c+'.traces' not in f: return
        raw=open(os.path.join(d,c+'.traces'),'rb').read(); raw=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw; x=raw.decode('utf8','replace')
        n=[int(v) for v in re.search(r'<imagesize width="(\d+)" height="(\d+)" depth="(\d+)"',x).groups()]; sp=[float(v) for v in re.search(r'<samplespacing x="([^"]+)" y="([^"]+)" z="([^"]+)"',x).groups()]
        with tifffile.TiffFile(os.path.join(d,im)) as t: sh=t.series[0].shape
        # one channel, trace made on this image, plausible voxel size in um, and a real trace
        return (k,c) if tuple(sh)==tuple(n[::-1]) and .1<sp[0]<1 and .1<sp[2]<=1 and sp[0]!=1 and x.count('<path ')>=30 else None
    except Exception: return
if __name__=='__main__':
    L=[(k,c) for k in('done','Confocal','2P') if os.path.isdir(folder(k)) for c in sorted(os.listdir(folder(k)))]
    with ThreadPoolExecutor(12) as ex: ok=[x for x in ex.map(check,L) if x]
    ac=sorted(c for k,c in ok if k=='done'); r=[c for k,c in ok if k!='done']; rgc=sorted(c for c in set(r) if r.count(c)==1 and c not in ac)
    print('unused and usable: %d amacrine, %d archive RGC'%(len(ac),len(rgc)))
    if len(sys.argv)>2:
        R=random.Random(int(sys.argv[3]) if len(sys.argv)>3 else 0); o=dict(newac=sorted(R.sample(ac,min(int(sys.argv[1]),len(ac)))),newrgc=sorted(R.sample(rgc,min(int(sys.argv[2]),len(rgc)))))
        json.dump(o,open(os.path.join(H,'new_test.json'),'w'),indent=1); print(json.dumps(o))
