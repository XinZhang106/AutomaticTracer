import os
import json,numpy as np; import ev4; from ev4 import *
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; V={}
for c in S['tune']+S['rtune']:
    if Q[c]<.9: continue
    z=load(c); par,um=z['par'],z['um']; st=E._steps(par,um); T=st.copy()
    for i in range(len(par)-1,-1,-1):
        if par[i]>=0: T[par[i]]+=T[i]
    I0=z['TI'][1]; r=np.exp(z['F'][:,1])*I0; ref=np.load(f'cand/{c}.npz')['cal'][1]; m=np.argmax([ (z['lab']==l+1).sum() for l in range(len(z['body']))]); 
    # the hand reference is for the cell the human traced
    rt=z['p'][int(np.argmin(z['d']))]; l=int(np.argmin([np.linalg.norm(np.array(b['xyz_um'])-rt) for b in z['body']])); b=z['body'][l]; D=np.linalg.norm(um-np.array(b['xyz_um']),axis=1); w=(z['lab']==l+1)&(par>=0)&(D>b['r_um']+1)&(D<b['r_um']+25)
    for tl in (50,100,200,400):
        for q in (.5,.6,.7,.8):
            k=w&(T>tl); V.setdefault((tl,q),[]).append(np.log((np.quantile(r[k],q) if k.sum()>10 else I0)/ref))
for k,v in sorted(V.items(),key=lambda x:np.std(x[1]))[:8]: print(k,'median ratio %.2f, spread (sd log) %.2f'%(np.exp(np.median(v)),np.std(v)),'range %.2f-%.2f'%(np.exp(min(v)),np.exp(max(v))))
