# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Passing spillover to the next weight: (a) leftover storage room, (b) leftover rounding error."""
import glob,os,numpy as np,torch
from math import log2
from safetensors import safe_open
print('(a) storage, exact, digits only: 4 base-5 digits alone take 10 bits;')
for n in (2,4,8,16): 
    b=-(-int(n*4*log2(5)*1e9)//10**9); print(f'    {n} weights sharing their leftover room: {b/n:.2f} bits each')
for f in glob.glob(os.environ['EGYPT_MODEL']+'/*.safetensors'):
    with safe_open(f,'pt') as h:
        k='model.layers.5.mlp.up_proj.weight'
        if k in h.keys(): W=h.get_tensor(k)[:512].double().numpy()
rng=np.random.default_rng(0); K=W.shape[1]
print('(b) rounded base-5 copies: error in the layer answer, each weight rounded alone vs spillover carried to the next weight')
for D in (2,3):
    top=(5**D-1)//2; s=np.abs(W).reshape(512,-1,128).max(-1).repeat(128,1)/top; q=W/s
    alone=np.rint(q); car=np.empty_like(q); e=np.zeros(512)
    for j in range(K): t=q[:,j]+e; car[:,j]=np.clip(np.rint(t),-top,top); e=t-car[:,j]
    for name,X in (('unrelated neighbouring inputs',rng.standard_normal((K,64))),('neighbouring inputs nearly alike',np.repeat(rng.standard_normal((K//64,64)),64,0)+.1*rng.standard_normal((K,64)))):
        y=W@X; r=lambda Q:np.linalg.norm((Q*s)@X-y)/np.linalg.norm(y); print(f'    {D} digits, {name}: alone {r(alone):.4f}, carried {r(car):.4f}')
