import os,sys
import sys,glob,numpy as np,inspect; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); import adaptive_engine as E,swcheck,tifffile,e2e
from common import *
src=inspect.getsource(E.find_axon).replace("    if not ok.any():","    global DBG; DBG=dict(depth=depth,edge=edge,H=H,single=single,straight=straight,mean=mean,mid=mid,b=np.zeros(2),um=um,tip=tip)\n    if not ok.any():",1); exec(src,E.__dict__)
def tree(fn):
    a=swcheck.check(fn)[4]; return a[:,6].astype(int)-1-(a[:,6]<0)*-1 if False else np.where(a[:,6]<0,-1,a[:,6].astype(int)-1),a[:,2:5],a
def extent(c):
    with tifffile.TiffFile(e2e.fn(c)) as t: sh=t.series[0].shape
    return np.array(sh[::-1])*np.array(swc(c)[3])
if __name__=='__main__':
    P=dict(E.DEFAULTS)
    for c in sys.argv[1].split(','):
        for fn in sorted(glob.glob(f'e2e/auto4/{c}_auto*.swc')):
            p,x,a=tree(fn); m,i=E.find_axon(p,x,dict(xyz_um=x[0],r_um=a[0,5]),extent(c),P); D=E.__dict__['DBG']; print(c,'mid %.1f tilt %s'%(D['mid'],np.round(D['b'][:2],1)),'found',i)
            q=np.where((D['H']>45)&(D['mean']<D['mid']-2.5)&(D['straight']>.5)&(D['single']>.5))[0]; seen=[]
            for j in q[np.argsort(-D['H'][q])]:
                t=D['tip'][j]
                if t in seen: continue
                seen.append(t); qq=q[D['tip'][q]==t]; jj=qq[0]; print('   start depth %.0f H %.0f single %.2f straight %.2f mean %.1f edge %s tip %s'%(D['depth'][jj],D['H'][jj],D['single'][jj],D['straight'][jj],D['mean'][jj],D['edge'][jj],x[t].round()))
                if len(seen)>4: break
