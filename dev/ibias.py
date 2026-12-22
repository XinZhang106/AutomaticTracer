import os
import json,sys,numpy as np; import ev4; from ev4 import *
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; G=[c for c in S['tune']+S['rtune'] if Q[c]>=.9 and c!='021924Ac3']; V=[('as is',.4),('fixed',.4),('fixed',.3),('fixed',.35)]; O={v:{} for v in V}
for c in G:
    z=load(c); par,um=z['par'],z['um']; st=E._steps(par,um); T=st.copy()
    for i in range(len(par)-1,-1,-1):
        if par[i]>=0: T[par[i]]+=T[i]
    F0=z['F'].copy(); F1=F0.copy()
    for l,b in enumerate(z['body']):
        D=np.linalg.norm(um-np.array(b['xyz_um']),axis=1); w=(z['lab']==l+1); k=w&(par>=0)&(D>b['r_um']+1)&(D<b['r_um']+25)&(T>100)
        if k.sum()>10: F1[w,1]-=np.quantile(F0[k,1],.8)
    im=img(c); sp=z['sp']; s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]])
    def ro(o,pp): U=um[o]; r=np.clip(E.smooth_tree(pp,E.half_width(sm,U,E.direction_xy(pp,U),s3,5.),6),.15,5.); r[pp<0]=.3; return r
    for v in V: z['F']=F0 if v[0]=='as is' else F1; o,pp,U,r=clean(z,select(z,v[1]),ro); O[v][c]=score(pp,U,z,z['lab'][o])
for v in V:
    for n in ('tune','rtune'): q=[c for c in G if c in S[n]]; print(v,n,' '.join('%s %.3f'%(k,np.mean([O[v][c][k] for c in q])) for k in('P','R','F','F15')),'med %.3f'%np.median([O[v][c]['F'] for c in q]))
