# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Do both formats agree as whole numbers, and does turning totals into decimals add an error?"""
import sys; sys.argv=['x','','']; import test_egypt5 as t,numpy as np,torch
rng=np.random.default_rng(3)
old=lambda y:y[1::2].astype(np.float64)*2.0**64+y[0::2].view(np.uint64).astype(np.float64)
def new(y): lo=y[0::2]; return (y[1::2]+(lo<0)).astype(np.float64)*2.0**64+lo.astype(np.float64)
for n in ('model.layers.0.mlp.down_proj.weight','model.layers.5.mlp.up_proj.weight','model.layers.20.self_attn.q_proj.weight'):
    u=t.layer(n)[:1024].view(torch.int16).numpy().view(np.uint16); A,B=t.Packed(u),t.PackedS(u); whole=True; wrong={'old':0,'new':0}; ab={'old':0,'new':0}; N=0
    for _ in range(20):
        x=np.clip(np.rint(rng.standard_normal(u.shape[1])*30),-127,127).astype(np.int8); r=[]
        for P in (A,B):
            z,y=P.prep(x); assert P.run(z,y,8)==0; T=[(int(y[2*i+1])<<64)|(int(y[2*i])&(2**64-1)) for i in range(P.M)]; e=P.rb.astype(int)-134
            true=np.array([float(v) for v in T]); r.append((T,e,{k:np.ldexp(f(y),e) for k,f in (('old',old),('new',new))})); [wrong.__setitem__(k,wrong[k]+int((f(y)!=true).sum())) for k,f in (('old',old),('new',new))]
        m=[int(min(a,b)) for a,b in zip(r[0][1],r[1][1])]; whole&=all((a<<int(ea-k))==(b<<int(eb-k)) for a,b,ea,eb,k in zip(r[0][0],r[1][0],r[0][1],r[1][1],m)); N+=len(m)
        for k in ab: ab[k]+=int((r[0][2][k]!=r[1][2][k]).sum())
    print(n,'| whole-number answers equal:',whole,f'| of {N}: decimals wrong',wrong,'of',2*N,'| formats disagree after conversion',ab,flush=True)
