# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Alternates every method so background load hits all of them alike; reports the median and the best."""
import sys; import test_egypt5 as t,numpy as np,torch,time
W=t.layer('model.layers.5.mlp.up_proj.weight')[:3072].clone(); u=W.view(torch.int16).numpy().view(np.uint16)
A,B=t.Packed(u),t.PackedS(u); x=np.random.default_rng(0).integers(-127,128,2048).astype(np.int8); z,y=A.prep(x); y2=y.copy(); xf=torch.from_numpy(x.astype(np.float32)); xb=xf.bfloat16(); F=W.float()
for th in (1,8):
    torch.set_num_threads(th); f={'13-bit format':lambda:A.run(z,y,th),'spillover format':lambda:B.run(z,y2,th),'original 16-bit':lambda:torch.mv(W,xb),'32-bit':lambda:torch.mv(F,xf)}; T={k:[] for k in f}
    e=time.perf_counter()+12
    while time.perf_counter()<e:
        for k,g in f.items(): a=time.perf_counter(); g(); T[k].append(time.perf_counter()-a)
    print(th,'thread(s):',' | '.join(f'{k} {np.median(v)*1e3:.2f} (best {min(v)*1e3:.2f}) ms' for k,v in T.items()),flush=True)
yv=lambda P,y:[((int(y[2*i+1])<<64)|(int(y[2*i])&(2**64-1)))<<(int(P.rb[i])+0) for i in range(P.M)]
print('both formats give the same answers:',yv(A,y)==yv(B,y2))
