import os,sys
import json,train2,learn,numpy as np
ms=[train2.fit(train2.cs,s) for s in range(3)]; nets=[]
for m in ms:
    a,b=m.steps[0][1],m.steps[1][1]; nets.append(dict(mean=[float('%.6g'%x) for x in a.mean_],scale=[float('%.6g'%x) for x in a.scale_],W=[[[float('%.5g'%v) for v in r] for r in w] for w in b.coefs_],b=[[float('%.5g'%v) for v in w] for w in b.intercepts_]))
json.dump(dict(version='0.3.0',trained_on=train2.cs,nets=nets),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite','auto_dendrite_model.json'),'w'))
import sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','auto_dendrite')); import adaptive_engine as E
X=train2.Z[train2.cs[0]]['X']; print('max diff',np.abs(E.predict(X,json.load(open(E.MODEL)))-np.mean([m.predict_proba(np.clip(X,-15,15))[:,1] for m in ms],0)).max(),X.shape)
