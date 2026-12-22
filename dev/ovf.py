import os,sys
import sys,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite'))
import ov,auto_dendrite as A
from common import *; from t2 import prep
def load(c):
    p,q,sp,im,st,d=prep(c); T=A.read_traces(f'e2e/adaptive/{c}_auto.traces'); Y,X=im.shape[1:]; fl=lambda a:(a[:,2]*Y+a[:,1])*X+a[:,0]; k=[];v=[]
    for x in T['paths'][len(st['paths']):]: a=fl(np.round(x['pts']).astype(int)); k+=list(a[1:]); v+=list(a[:-1])
    return p,q,sp,im,st,d,k,v,np.concatenate([fl(np.round(x['pts']).astype(int)) for x in st['paths']])
if __name__=='__main__':
    for c in sys.argv[1].split(','):
        p,q,sp,im,st,d,k,v,sd=load(c); ov.overlay(c,k,v,sd,im.shape,f'ovt_{c}.jpg')
