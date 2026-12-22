import os
import json,sys,time,numpy as np,warnings; warnings.filterwarnings('ignore')
import learn; from sklearn.neural_network import MLPClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); A=S['tune']; R=S['rtune']; cs=A+R; Z={c:learn.loadc(c) for c in cs}; print('loaded',flush=True)
def fit(cs,seed=0,hid=(24,)):
    r=np.random.default_rng(seed); X=[];Y=[];W=[]
    for c in cs:
        z=Z[c]; n=len(z['L'])
        # drop cells whose human trace is clearly not a usable label set (candidate recall < 0.7)
        i=r.permutation(n)[:8000]; X.append(z['X'][i]); Y.append(z['y'][i]>.5); w=z['L'][i]; W.append(w/w.sum())
    X=np.vstack(X);Y=np.concatenate(Y).astype(int);p=np.concatenate(W); p/=p.sum(); i=r.choice(len(X),80000,p=p)
    m=make_pipeline(StandardScaler(),MLPClassifier(hid,alpha=.05,learning_rate_init=3e-3,max_iter=25,early_stopping=True,random_state=seed)); m.fit(np.clip(X[i],-15,15),Y[i]); return m
if __name__=='__main__':
    folds=[[c for j,c in enumerate(A) if j%6==f]+[c for j,c in enumerate(R) if j%6==f] for f in range(6)]; P={}
    for f in folds:
        ms=[fit([c for c in cs if c not in f],s) for s in range(3)]
        for c in f: P[c]=np.mean([m.predict_proba(np.clip(Z[c]['X'],-15,15))[:,1] for m in ms],0)
    np.savez('cv2.npz',**P); print('fitted',flush=True)
    for bias,sm in ((.4,0),(.4,5),(.3,5),(.5,5),(.4,8)):
        o={c:learn.score_nodes(Z[c],learn.nodes(Z[c],learn.dp(P[c],Z[c]['L'],Z[c]['pp'],bias),sm)) for c in cs}; g=lambda q,k,f=np.mean:f([o[c][k] for c in q])
        print(bias,sm,'AC P %.3f R %.3f F %.3f med %.3f | RGC P %.3f R %.3f F %.3f med %.3f'%(g(A,'P'),g(A,'R'),g(A,'F'),g(A,'F',np.median),g(R,'P'),g(R,'R'),g(R,'F'),g(R,'F',np.median)),'| F1.5um AC %.3f RGC %.3f'%tuple(np.median([2*o[c]['P15']*o[c]['R15']/(o[c]['P15']+o[c]['R15']+1e-9) for c in q]) for q in (A,R)),flush=True)
        if (bias,sm)==(.4,5): print('   ',' '.join('%s %.2f/%.2f'%(c,o[c]['P'],o[c]['R']) for c in cs),flush=True); json.dump(o,open('cv2.json','w'))
