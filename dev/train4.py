import json,sys,time,warnings,numpy as np; warnings.filterwarnings('ignore'); import os
from ev4 import *; import axon as AXP
from sklearn.neural_network import MLPClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; cs=[c for c in S['tune']+S['rtune'] if Q[c]>=.85 and c not in('021924Ac3','061225Ac2')]
def get(c):
    z=load(c); par,um=z['par'],z['um']; X,pid,L,pp=E.piece_features(par,um,z['F'],8.); p,q=z['p'],z['q']; e=(q>=0)&(np.linalg.norm(p-p[q],axis=1)<8); G=h.dens(p[e],p[q[e]]); k=np.where(pid>=0)[0]; d=cKDTree(G).query(um[k])[0]; y=np.bincount(pid[k],d<=2,len(L))/np.bincount(pid[k],minlength=len(L)); lab=np.zeros(len(L),int); lab[pid[k]]=z['lab'][k]
    # cell the human traced = label holding most matched length
    m=np.bincount(lab,y*L); cell=int(np.argmax(m)); use=lab==cell
    # known axon (from the automatic trace) is not a negative example
    import glob,swcheck
    for fn in glob.glob(f'e2e/auto4/{c}_auto*.swc'):
        a=swcheck.check(fn)[4]; pr=np.where(a[:,6]<0,-1,a[:,6].astype(int)-1); m_,i=E.find_axon(pr,a[:,2:5],dict(xyz_um=a[0,2:5],r_um=a[0,5]),np.array(z['shape'])[::-1]*z['sp'],dict(E.DEFAULTS))
        if i: near=cKDTree(a[m_,2:5]).query(um[k])[0]<4; sh=np.bincount(pid[k],near,len(L))/np.bincount(pid[k],minlength=len(L)); use&=~((sh>.5)&(y<.5))
    return dict(z=z,X=X,y=y,L=L,use=use)
Z={c:get(c) for c in cs}; print('loaded',len(cs),flush=True)
def fit(tr,seed,hid=(32,),al=.05):
    r=np.random.default_rng(seed); X=[];Y=[];W=[]
    for c in tr:
        d=Z[c]; i=np.where(d['use'])[0]; i=r.permutation(i)[:9000]; X.append(d['X'][i]);Y.append(d['y'][i]>.5);W.append(d['L'][i]/d['L'][i].sum())
    X=np.vstack(X);Y=np.concatenate(Y).astype(int);W=np.concatenate(W); i=r.choice(len(X),90000,p=W/W.sum()); m=make_pipeline(StandardScaler(),MLPClassifier(hid,alpha=al,learning_rate_init=3e-3,max_iter=30,early_stopping=True,random_state=seed)); m.fit(np.clip(X[i],-15,15),Y[i]); return m
if __name__=='__main__':
    A=[c for c in cs if c in S['tune']]; R=[c for c in cs if c in S['rtune']]; P={}
    for f in range(6):
        te=[c for j,c in enumerate(A) if j%6==f]+[c for j,c in enumerate(R) if j%6==f]; ms=[fit([c for c in cs if c not in te],s) for s in range(3)]
        for c in te: P[c]=np.mean([m.predict_proba(np.clip(Z[c]['X'],-15,15))[:,1] for m in ms],0)
    np.savez('cv4.npz',**P); print('fitted',flush=True); V=[('old',.4),('new',.3),('new',.4),('new',.5)]; O={v:{} for v in V}; rc={}
    old=json.load(open(E.MODEL)); G=[c for c in cs if Q[c]>=.9]
    for c in G:
        z=Z[c]['z']; im=img(c); sp=z['sp']; s3=(sp[2],sp[1],sp[0]); a=E.flatten_background(im); sm=ndi.gaussian_filter(a,[.5/s3[0],.2/s3[1],.2/s3[2]]); del im,a
        def ro(o,pp): U=z['um'][o]; r=np.clip(E.smooth_tree(pp,E.half_width(sm,U,E.direction_xy(pp,U),s3,5.),6),.15,5.); r[pp<0]=.3; return r
        for v in V:
            pr=E.predict(Z[c]['X'],old) if v[0]=='old' else P[c]; nd=select(z,v[1],prob=pr); o,pp,U,r=clean(z,nd,ro); O[v][c]=score(pp,U,z,z['lab'][o])
    for v in V:
        for n,q in (('AC',A),('RGC',R)): q=[c for c in q if c in G]; print(v,n,' '.join('%s %.3f'%(k,np.mean([O[v][c][k] for c in q])) for k in('P','R','F','F15')),'med %.3f'%np.median([O[v][c]['F'] for c in q]),flush=True)
    json.dump({str(v):O[v] for v in V},open('cv4.json','w'))
