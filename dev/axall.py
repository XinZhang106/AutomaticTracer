import os
import sys,json; from axd import *
S=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'split.json')))
for n in sys.argv[1].split(','):
    for c in S[n]:
        for fn in sorted(glob.glob(f'e2e/auto4/{c}_auto*.swc')):
            p,x,a=tree(fn); m,i=E.find_axon(p,x,dict(xyz_um=x[0],r_um=a[0,5]),extent(c),dict(E.DEFAULTS)); 
            if i: print(n,c,fn[-9:-4],{k:round(v) for k,v in i.items()},flush=True)
print('checked')
