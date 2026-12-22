import os
import json,numpy as np,learn
from numba import njit
@njit(cache=True)
def drop(par,st,um,keep,smin,reach,big):
    n=len(par); H=np.zeros(n); tip=np.arange(n); best=np.full(n,-1,np.int32); o=np.zeros(n,np.bool_)
    for i in range(n-1,-1,-1):
        q=par[i]
        if q>=0 and keep[i] and H[i]+st[i]>H[q]: H[q]=H[i]+st[i]; best[q]=i; tip[q]=tip[i]
    for i in range(n):
        q=par[i]
        if q<0: o[i]=True
        elif keep[i] and o[q]:
            if best[q]==i and par[q]>=0: o[i]=True
            else:
                L=H[i]+st[i]; t=tip[i]; r=np.sqrt((um[t,0]-um[q,0])**2+(um[t,1]-um[q,1])**2)
                o[i]=L>=smin and (r>=reach or L>=big)
    return o
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json'))); A,R=S['tune'],S['rtune']; Q={r['cell']:r['visible'] for r in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'qc.json')))}; cs=[c for c in A+R if Q[c]>=.9]; P=np.load('cv2.npz')
def nodes(z,kp,a):
    par=z['par']; k=np.zeros(len(par),bool); m=z['pid']>=0; k[m]=kp[z['pid'][m]]; st=np.where(par>=0,np.linalg.norm(z['um']-z['um'][par],axis=1),0.)
    for _ in range(2): k=drop(par,st,z['um'],k,*a)&(par>=0)
    return k
if __name__=='__main__':
    V=[(5,0,1e9),(5,3,20),(5,4,20),(6,5,25),(8,6,30),(8,7,40)]; o={v:{} for v in V}
    for c in cs:
        z=learn.loadc(c); kp=learn.dp(P[c],z['L'],z['pp'],.4)
        for v in V: o[v][c]=learn.score_nodes(z,nodes(z,kp,v))
    for v in V:
        g=lambda q,k:np.mean([o[v][c][k] for c in cs if c in q]); f=lambda q:np.mean([2*o[v][c]['P15']*o[v][c]['R15']/(o[v][c]['P15']+o[v][c]['R15']) for c in cs if c in q])
        print(v,'AC P %.3f R %.3f F %.3f F1.5 %.3f | RGC P %.3f R %.3f F %.3f F1.5 %.3f'%(g(A,'P'),g(A,'R'),g(A,'F'),f(A),g(R,'P'),g(R,'R'),g(R,'F'),f(R)),flush=True)
