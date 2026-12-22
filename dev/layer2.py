import os
import json,sys,numpy as np,pickle; import ev4; from ev4 import *; from layer import plane
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; G=[c for c in S['tune']+S['rtune'] if Q[c]>=.9 and c!='021924Ac3']; V=[None]+[(a,b,t) for a,b in((.3,3),(.5,3)) for t in(.6,.7,.8,.9)]; O={v:{} for v in V}
for c in G:
    z=load(c); X,pid,L,pp0=E.piece_features(z['par'],z['um'],z['F'],8.); pr=E.predict(X,MODEL); pn=np.where(pid>=0,pr[np.maximum(pid,0)],1.); o,pp,U,r=clean(z,select(z,.4),lambda o,q,z=z,c=c:rad(c,z,o,q) if False else RR(o,q)) if False else (None,)*4
    im=img(c); sp=z['sp']; s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]])
    def ro(o,pp): U=z['um'][o]; r=np.clip(E.smooth_tree(pp,E.half_width(sm,U,E.direction_xy(pp,U),s3,5.),6),.15,5.); r[pp<0]=.3; return r
    o,pp,U,r=clean(z,select(z,.4),ro); lab=z['lab'][o]; P=pn[o]
    for v in V:
        k=pp>=0
        if v:
            for l,b in enumerate(z['body']):
                m=np.where(lab==l+1)[0]; ix=np.full(len(lab),-1); ix[m]=np.arange(len(m)); q=np.where(pp[m]>=0,ix[pp[m]],-1)
                if (q>=0).sum()<100: continue
                u=U[m]; cc=np.array(b['xyz_um']); s,mid,mad=plane(q,u,cc,b['r_um'],np.where(q>=0,1.,0)); 
                if mid<2: continue
                D=np.linalg.norm((u-cc)[:,:2],axis=1); fl=(s<min(v[0]*mid,mid-v[1]))&(D>b['r_um']+15); st=E._steps(q,u); T=st.copy();F=st*fl;W=st*P[m]
                for i in range(len(q)-1,-1,-1):
                    if q[i]>=0: T[q[i]]+=T[i];F[q[i]]+=F[i];W[q[i]]+=W[i]
                cut=np.zeros(len(q),bool)
                for i in range(len(q)):
                    if q[i]>=0: cut[i]=cut[q[i]] or (fl[i] and F[i]>.6*T[i] and W[i]<v[2]*T[i])
                k[m[cut]]=False
            for _ in range(1): k=E._drop_spurs(pp,E._steps(pp,U),U,k,6,5,25)&(pp>=0)
        O[v][c]=score(np.where(k,pp,-1),U,z,lab)
for v in V: print(v,' | '.join('%s P %.3f R %.3f F %.3f F1.5 %.3f med %.3f'%(n,*[np.mean([O[v][c][k] for c in G if c in S[n]]) for k in('P','R','F','F15')],np.median([O[v][c]['F'] for c in G if c in S[n]])) for n in('tune','rtune')))
