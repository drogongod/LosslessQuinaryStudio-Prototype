# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Which numbers can be written with a finite number of digits in each base?"""
from fractions import Fraction as F
from math import gcd
def finite(q,b):
    d=q.denominator
    while gcd(d,b)>1: d//=gcd(d,b)
    return d==1
for n,d in ((1,2),(1,3),(1,4),(1,5),(1,10),(3,25)):
    q=F(n,d); print(f'{n}/{d:<3} exact in: '+', '.join(f'base {b} {"yes" if finite(q,b) else "NO"}' for b in (2,3,5,10)))
import glob,os,torch
from safetensors import safe_open
for f in glob.glob(os.environ['EGYPT_MODEL']+'/*.safetensors'):
    with safe_open(f,'pt') as h:
        k='model.layers.5.mlp.up_proj.weight'
        if k in h.keys(): w=[F(v) for v in h.get_tensor(k)[:10].float().flatten().tolist() if v]
print(len(w),'real weights')
for b,digits in ((3,6),(5,4)):
    direct=sum(finite(q,b) for q in w); reach=(b**digits-1)//2; ok=0
    for q in w:
        m=abs(q.numerator); r=m; back=0; p=1; c=0      # shift by powers of two first, then whole-number digits
        while r: d=(r+b//2)%b-b//2; back+=d*p; r=(r-d)//b; p*=b; c+=1
        ok+=back==m and c<=digits
    print(f'base {b}: written straight as a fraction, exact {direct}; after shifting by twos, exact {ok} using at most {digits} digits')
