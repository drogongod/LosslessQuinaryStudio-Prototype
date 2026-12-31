# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Exactness, no-multiply, rounding, size and speed checks for egypt5.c. Usage: python test_egypt5.py [exact|speed|model] [spill]"""
import shutil,sys,os,glob,time,re,subprocess,ctypes as C,numpy as np,torch
from safetensors import safe_open
EXT='.dll' if os.name=='nt' else '.so'; HERE=os.path.dirname(os.path.abspath(__file__)); L=C.CDLL(HERE+'/egypt5'+EXT); L.egypt5_pack.restype=C.c_int64
MODEL=os.environ.get('EGYPT_MODEL','')   # folder of a BF16 .safetensors model; tests expect Qwen3-1.7B layer names
if not MODEL: sys.exit('Set EGYPT_MODEL to the folder of a BF16 Qwen3-1.7B model.')
p=lambda a:a.ctypes.data_as(C.c_void_p); fails=[]
def check(name,ok,info=''):
    print(('PASS ' if ok else 'FAIL ')+name,info,flush=True); fails.extend([] if ok else [name])
class Packed:
    def __init__(s,u):
        M,k=u.shape; K=(k+127)//128*128; s.M,s.k,s.K=M,k,K; w=np.zeros((M,K),np.uint16); w[:,:k]=u; w=np.ascontiguousarray(w)
        G=K//128; s.b=np.zeros(M*G*208,np.uint8); s.t=np.zeros(M*G,np.uint8); s.c=np.zeros(M*G,np.uint8); s.rb=np.zeros(M,np.int16); s.rs=np.zeros(M+1,np.uint32)
        cap=M*K; o=np.zeros(cap,np.uint8); r=np.zeros(cap,np.uint16)
        n=L.egypt5_pack(p(w),M,K,p(s.b),p(s.t),p(s.c),p(s.rb),p(s.rs),p(o),p(r),C.c_int64(cap)); assert n>=0
        s.o=o[:max(n,1)].copy(); s.r=r[:max(n,1)].copy(); s.n=n
        s.bytes=sum(a.nbytes for a in (s.b,s.t,s.c,s.rb,s.rs))+3*n
    def unpack(s):
        w=np.empty((s.M,s.K),np.uint16); L.egypt5_unpack(p(w),s.M,s.K,p(s.b),p(s.t),p(s.c),p(s.o),p(s.r)); return w[:,:s.k]
    def prep(s,x): z=np.zeros(s.K,np.int8); z[:s.k]=x; return z,np.zeros(2*s.M,np.int64)
    def run(s,z,y,th): return L.egypt5_matvec(p(s.b),p(s.t),p(s.c),p(s.rb),p(s.rs),p(s.o),p(s.r),p(z),s.M,s.K,p(y),th)
LS=C.CDLL(HERE+'/egypt5s'+EXT); LS.egypt5s_pack.restype=C.c_int64
class PackedS(Packed):          # smaller spillover format
    def __init__(s,u):
        M,k=u.shape; K=(k+127)//128*128; s.M,s.k,s.K=M,k,K; w=np.zeros((M,K),np.uint16); w[:,:k]=u; G=K//128
        s.b=np.zeros(M*G*176,np.uint8); s.t=np.zeros(M*G,np.uint8); s.rb=np.zeros(M,np.int16); s.rs=np.zeros(M+1,np.int64); s.rr=np.zeros(M+1,np.int64)
        sp=np.zeros(M*K*3//8+M+16,np.uint8); r=np.zeros(M*K,np.uint16)
        s.n=LS.egypt5s_pack(p(w),M,K,p(s.b),p(s.t),p(s.rb),p(sp),p(s.rs),p(r),p(s.rr)); s.sp=sp[:s.rs[M]+8].copy(); s.r=r[:max(s.n,1)].copy()
        s.bytes=sum(a.nbytes for a in (s.b,s.t,s.rb,s.rs,s.rr,s.sp))+2*s.n
    def unpack(s):
        w=np.empty((s.M,s.K),np.uint16); LS.egypt5s_unpack(p(w),s.M,s.K,p(s.b),p(s.t),p(s.sp),p(s.rs),p(s.r)); return w[:,:s.k]
    def run(s,z,y,th): return LS.egypt5s_matvec(p(s.b),p(s.t),p(s.rb),p(s.sp),p(s.rs),p(s.r),p(s.rr),p(z),s.M,s.K,p(y),th)
if len(sys.argv)>2 and sys.argv[2]=='spill': Packed=PackedS
def exact(u,x,rb):   # Python whole numbers of unlimited size: the independent answer key
    ex=(u>>7).astype(int)&255; m=np.where(ex>0,(u&127)|128,u&127).astype(np.int64); m=np.where(u&0x8000,-m,m); e=np.maximum(ex,1); q=m*x.astype(np.int64)
    out=[]
    for r in range(u.shape[0]): out.append(sum(int(q[r][e[r]==v].sum())<<(int(v)-int(rb[r])) for v in np.unique(e[r]) if v>=rb[r]))
    return out
def tensors():
    for f in sorted(glob.glob(MODEL+'/*.safetensors')):
        with safe_open(f,'pt') as h:
            for k in h.keys(): yield k,h.get_tensor(k)
def layer(n):
    for f in glob.glob(MODEL+'/*.safetensors'):
        with safe_open(f,'pt') as h:
            if n in h.keys(): return h.get_tensor(n)
def t_exact():
    rng=np.random.default_rng(0)
    allb=np.arange(65536,dtype=np.uint16).reshape(256,256); check('all 65,536 possible BF16 patterns come back bit for bit',(Packed(allb).unpack()==allb).all())
    fin=lambda u:np.where((u>>7&255)==255,0,u).astype(np.uint16)
    big=np.full((8,512),0x3FFF,np.uint16); wild=Packed(fin(rng.integers(0,65536,(64,512)).astype(np.uint16))); check('rows too wide to run safely are refused, not answered wrongly',wild.run(*wild.prep(np.ones(512,np.int8)),8)==64)
    cases={'very wide but allowed range':((rng.integers(60,140,(64,512))<<7|rng.integers(0,128,(64,512))|rng.integers(0,2,(64,512))<<15).astype(np.uint16),127),'largest values, extreme inputs':(big,127),'odd width':(fin(rng.integers(0x3000,0x4000,(33,301)).astype(np.uint16)),None)}
    for n in ('model.layers.5.mlp.up_proj.weight','model.layers.20.self_attn.q_proj.weight'): cases['real '+n]=(layer(n).view(torch.int16).numpy().view(np.uint16),None)
    for n,(u,v) in cases.items():
        P=Packed(u); x=np.full(u.shape[1],v,np.int8) if v else rng.integers(-127,128,u.shape[1]).astype(np.int8)
        z,y=P.prep(x); ran=P.run(z,y,8)==0; got=[(int(y[2*i+1])<<64)|(int(y[2*i])&(2**64-1)) for i in range(P.M)]
        bad=sum(a!=b for a,b in zip(got,exact(u,x,P.rb))); check(f'{n} {u.shape}',(P.unpack()==u).all() and ran and bad==0,f'{"REFUSED TO RUN; " if not ran else ""}wrong answers {bad} of {P.M}; {P.bytes*8/u.size:.2f} bits/weight')
    od=shutil.which('objdump') or sys.exit('objdump (part of gcc/binutils) must be on PATH for the no-multiply check')
    d=subprocess.run([od,'-d',HERE+'/egypt5'+EXT],capture_output=True,text=True).stdout
    d+='\n\n'+subprocess.run([od,'-d',HERE+'/egypt5s'+EXT],capture_output=True,text=True).stdout
    def muls(fn):
        body=re.search(r'<_?'+fn+r'>:\n(.*?)\n\n',d,re.S).group(1); ops=[l.split('\t')[2].split()[0] for l in body.split('\n') if l.count('\t')>=2 and l.split('\t')[2].split()]
        return len(ops),sorted({o for o in ops if re.search(r'mul|madd|fm|div|call',o)})
    n,m=muls('egypt5s_row' if Packed is PackedS else 'egypt5_row'); check('no multiply, divide or hidden call in the Egyptian machine code',n>100 and not m,f'{n} instructions, found {m}')
    n,m=muls('ordinary_row'); check('detector does catch ordinary multiplication',bool(m),str(m))
def t_speed():
    W=layer('model.layers.5.mlp.up_proj.weight')[:3072].clone(); u=W.view(torch.int16).numpy().view(np.uint16); P=Packed(u); x=np.random.default_rng(0).integers(-127,128,W.shape[1]).astype(np.int8); z,y=P.prep(x)
    def med(f,s=1.5):
        f(); t=[]; e=time.perf_counter()+s
        while time.perf_counter()<e: a=time.perf_counter(); f(); t.append(time.perf_counter()-a)
        return np.median(t)*1e3
    xf=torch.from_numpy(x.astype(np.float32)); Wf=W.float(); xb=xf.bfloat16(); print(f'layer {tuple(W.shape)}, {P.bytes*8/u.size:.2f} bits/weight')
    for th in (1,8):
        torch.set_num_threads(th); print(f'{th} thread(s): Egyptian base-5 exact {med(lambda:P.run(z,y,th)):.2f} ms | original 16-bit ordinary {med(lambda:torch.mv(W,xb)):.2f} ms | 32-bit ordinary {med(lambda:torch.mv(Wf,xf)):.2f} ms',flush=True)
def t_model():
    a=b=n=bad=wide=0
    for k,t in tensors():
        u=t.view(torch.int16).numpy().view(np.uint16); a+=u.nbytes; n+=1
        if u.ndim!=2: b+=u.nbytes; continue
        for i in range(0,u.shape[0],8192): c=u[i:i+8192]; P=Packed(c); b+=P.bytes; bad+=int((P.unpack()!=c).sum()); wide+=int((P.rb==32767).sum())
    check(f'whole Qwen3-1.7B, {n} tensors, every bit back',bad==0,f'{a/1e9:.3f} GB -> {b/1e9:.3f} GB = {b/a:.3f}x, wrong weights {bad}, rows refused {wide}')
if __name__=='__main__': {'exact':t_exact,'speed':t_speed,'model':t_model}[sys.argv[1]]()
if __name__=='__main__': print('RESULT','FAILED: '+str(fails) if fails else 'ok'); sys.exit(bool(fails))
