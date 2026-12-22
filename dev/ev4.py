import os
"""prototype of selection -> one line -> spurs on cached automatic candidates"""
import sys,json,time,numpy as np,pickle; import post,h,learn,sh; E=post.E; from common import *; from scipy.spatial import cKDTree
MODEL=json.load(open(E.MODEL)); PR=E.DEFAULTS
def load(c):
    z=dict(np.load(f'acand/{c}.npz')); z['q']=z['q'].astype(int); z['body']=json.loads(str(z['body'])); z['par']=z['par'].astype(np.int64); return z
def rad(c,z,o,pp):
    im=img(c); sp=z['sp']; s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]]); U=z['um'][o]; return np.clip(E.smooth_tree(pp,E.half_width(sm,U,E.direction_xy(pp,U),s3,5.),6),.15,5.)
from scipy import ndimage as ndi
def select(z,bias=.4,model=MODEL,prob=None):
    par,um=z['par'],z['um']; X,pid,L,pp=E.piece_features(par,um,z['F'],8.); st=E._steps(par,um); k=pid>=0; cnt=np.bincount(pid[k],minlength=len(L)); pr=E.predict(X,model) if prob is None else prob; node=np.zeros(len(par),bool); kp=E._best_subtree(L*(pr-bias),pp); node[k]=kp[pid[k]]
    bl=np.bincount(pid[k],E._in_blur(um,z['F'][:,0],node,PR)[k],len(L))/cnt; pr=np.where(bl>.5,np.minimum(pr,.1),pr); node[k]=E._best_subtree(L*(pr-bias),pp)[pid[k]]
    return node&(par>=0)
def clean(z,node,r_of,spur=(6,5,25)):
    par,um=z['par'],z['um']; o,pp=E._compact(np.where(node,par,np.where(par<0,-1,-2))); r=r_of(o,pp); U=um[o]
    nw=E.one_line_per_process(pp,U,pp>=0,r,PR); o2,p2=E._compact(nw); U=U[o2]; r=r[o2]; st=E._steps(p2,U); k=p2>=0
    for _ in range(2): k=E._drop_spurs(p2,st,U,k,*spur)&(p2>=0)
    o3,p3=E._compact(np.where(k,p2,np.where(p2<0,-1,-2))); return o[o2[o3]],p3,U[o3],r[o3]
def score(par,um,z,lab=None):
    """best-matching cell against the human trace; nothing excluded but the soma (8 um)"""
    p,q,d=z['p'],z['q'],z['d']; e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=h.dens(p[e],p[q[e]]); best=None; tg=cKDTree(G)
    for l in range(len(z['body'])):
        k=(par>=0)&((lab==l+1) if lab is not None else True)
        if not k.any(): continue
        b=z['body'][l]; c=np.array(b['xyz_um']); R=b['r_um']+4; A=h.dens(um[k],um[par[k]]); A=A[np.linalg.norm(A-c,axis=1)>R]; g=G[np.linalg.norm(G-c,axis=1)>R]
        if len(A)==0: continue
        a=tg.query(A)[0]; t=cKDTree(A).query(g)[0]; f=lambda x:(lambda P,Q:(P,Q,2*P*Q/(P+Q+1e-9)))((a<=x).mean(),(t<=x).mean()); r=dict(P=f(3)[0],R=f(3)[1],F=f(3)[2],F15=f(1.5)[2],ratio=(a<=3).sum()/max((t<=3).sum(),1),len=len(A)/2,hlen=len(g)/2,cell=l+1)
        if best is None or r['F']>best['F']: best=r
    return best or dict(P=0,R=0,F=0,F15=0,ratio=1,len=0,hlen=0,cell=0)
if __name__=='__main__':
    S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; O={}
    for c in S['tune']+S['rtune']:
        if Q[c]<.9: continue
        t=time.time(); z=load(c); nd=select(z); o,pp,U,r=clean(z,nd,lambda o,pp:rad(c,z,o,pp)); s=score(pp,U,z,z['lab'][o]); O[c]=s; print(c,'cells',len(z['body']),' '.join('%s %.2f'%(k,s[k]) for k in('P','R','F','F15','ratio')),'len %d/%d r %.2f'%(s['len'],s['hlen'],np.median(r)),round(time.time()-t),flush=True)
    for n,cs in (('AC',S['tune']),('RGC',S['rtune'])): print(n,' '.join('%s %.3f'%(k,np.mean([O[c][k] for c in cs if c in O])) for k in('P','R','F','F15','ratio')),'medF %.3f'%np.median([O[c]['F'] for c in cs if c in O]))
