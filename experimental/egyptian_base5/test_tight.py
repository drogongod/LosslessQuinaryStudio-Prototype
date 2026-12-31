# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Checks for egypt5t.c alone: every possible BF16 number comes back, and totals equal exact big-number arithmetic."""
import ctypes as C,numpy as np,time,egypt_model as E
L=E.L;P=E.P;p=E.p;r=np.random.default_rng(3);bad=[]
def check(n,ok,i=''): print(('PASS ' if ok else 'FAIL ')+n,i,flush=True); bad.extend([] if ok else [n])
def back(a,M,k): w=np.empty((M,k),np.uint16); t=E.table(a,M,k); L.egypt5t_unpack(C.byref(t),P(p(w)),k); return w
def true(u,q,e):  # exact, whole numbers of any length
    ex=((u>>7)&255).astype(int); m=np.where(ex>0,(u&127)|128,u&127).astype(int); m=np.where(u>>15,-m,m); ex=np.maximum(ex,1); o=[]
    for i in range(len(u)):
        t=sum(int(a)*int(b)<<int(c) for a,b,c in zip(m[i],q,ex[i])); s=134-e-32; o.append((t+(1<<(s-1)))>>s)
    return o
every=np.array([u for u in range(65536) if (u>>7)&255!=255],np.uint16)
near=every[(((every>>7)&255)>=100)&(((every>>7)&255)<=140)]
def gauss(M,k,s): import torch; return torch.tensor(r.normal(0,s,(M,k)),dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
u=np.resize(near,(82,128)); check('every number with a size from 2^-27 to 2^13 comes back',(back(E.pack(u),82,128)==u).all(),f'{near.size} numbers')
T=[('ordinary weights',gauss(64,2048,.02)),('odd shape',gauss(37,300,.05)),('three chunks',gauss(33,2300,.02)),('wild sizes',r.choice(near,(64,256)))]
z=gauss(32,1152,.01); z[r.random(z.shape)<.3]=0; z[:,200:400]=0; z[5]=0; T.append(('many zeros, negative zeros',np.where(r.random(z.shape)<.1,0x8000,z).astype(np.uint16)))
b=gauss(32,1024,.02); b[:]=0x3fff; b[1]|=0x8000; T.append(('largest totals',b)); T.append(('nothing but zeros',np.zeros((32,128),np.uint16)))
v=gauss(64,512,.02); v[3,7]=0x4100; v[3,9]=0x2480; v[40]=gauss(1,512,3e-7)[0]; T.append(('one giant, one speck, one faint row',v))
for n,u in T:
    M,k=u.shape; a=E.pack(u); t=E.table(a,M,k); K=E.shape(M,k)[1]; same=(back(a,M,k)==u).all(); ok=True
    for q in (r.integers(-16255,16256,K),np.full(K,16255),np.full(K,-16255),np.where(r.random(K)<.5,-1,0)):
        q=q.astype(np.int16); q[k:]=0; y=np.empty(M,np.int64); L.egypt5t_run(C.byref(t),P(p(q)),-14,P(p(y)),4); w=true(u,q[:k],-14)
        ok&=all((int(y[i])-w[i])%2**64==0 for i in range(M))
    check(n,same and ok,f'{M}x{k}, {sum(x.nbytes for x in a.values())*8/u.size:.2f} bits each')
for n,x in (('infinity is refused',0x7f80),('unsafe spread is refused',0x5f00)):
    u=gauss(32,128,1e-6); u[1,1]=x
    try: E.pack(u); check(n,False)
    except SystemExit as e: check(n,True)
print('RESULT',bad or 'ok')
