import os
import json,sys,numpy as np; import ev4; from ev4 import *; from numba import njit
def climb(par,um,far,rise,run,sub):
    """True for nodes below a steep climb whose subtree is short"""
    n=len(par); st=E._steps(par,um); T=st.copy()
    for i in range(n-1,-1,-1):
        if par[i]>=0: T[par[i]]+=T[i]
    cut=np.zeros(n,bool)
    for i in range(n):
        q=par[i]
        if q<0: continue
        if cut[q]: cut[i]=True; continue
        if not far[i] or T[i]>sub: continue
        # look back along the path while lateral distance stays < run
        u=i
        while par[u]>=0 and np.hypot(um[u,0]-um[i,0],um[u,1]-um[i,1])<=run:
            if abs(um[u,2]-um[i,2])>=rise: cut[i]=True; break
            u=par[u]
    return cut
if __name__=='__main__':
    S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; G=[c for c in S['tune']+S['rtune'] if Q[c]>=.9 and c!='021924Ac3']; V=[None,(4,1.5,50),(4,2.5,50),(3,1.5,50),(3,2.,80),(5,2.5,100),(4,2,150)]; O={v:{} for v in V}
    for c in G:
        z=load(c); im=img(c); sp=z['sp']; s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]])
        def ro(o,pp): U=z['um'][o]; r=np.clip(E.smooth_tree(pp,E.half_width(sm,U,E.direction_xy(pp,U),s3,5.),6),.15,5.); r[pp<0]=.3; return r
        o,pp,U,r=clean(z,select(z,.4),ro); lab=z['lab'][o]; far=np.min([np.linalg.norm(U-np.array(b['xyz_um']),axis=1)-b['r_um'] for b in z['body']],0)>15
        for v in V:
            if v is None: O[v][c]=score(pp,U,z,lab); continue
            k=(pp>=0)&~climb(pp,U,far,*v); 
            for _ in range(2): k=E._drop_spurs(pp,E._steps(pp,U),U,k,6,5,25)&(pp>=0)
            O[v][c]=score(np.where(k,pp,-1),U,z,lab)
    for v in V:
        for n in ('tune','rtune'): q=[c for c in G if c in S[n]]; print(v,n,' '.join('%s %.3f'%(k,np.mean([O[v][c][k] for c in q])) for k in('P','R','F','F15')),'med %.3f'%np.median([O[v][c]['F'] for c in q]))
