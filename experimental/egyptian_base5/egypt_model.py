# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Runs a Qwen3-type BF16 model entirely in Egyptian whole-number math (egypt_model.c).
Python here only loads files, hands over whole numbers and prints words; it does no model math."""
import os,sys,glob,json,time,shutil,hashlib,ctypes as C,numpy as np
THREADS=min(24,os.cpu_count() or 1); HERE=os.path.dirname(os.path.abspath(__file__)); EXT='.dll' if os.name=='nt' else '.so'
L=C.CDLL(HERE+'/egypt_model'+EXT); L.egypt5_pack.restype=C.c_int64
P=C.c_void_p; I=C.c_int32; p=lambda a:a.ctypes.data_as(P).value
class Mat(C.Structure): _fields_=[(n,P) for n in 'blocks gtop gcount opos oraw rowbase rowstart rowgroup'.split()]+[(n,I) for n in 'M K G pad'.split()]
class NormW(C.Structure): _fields_=[('sig',P),('down',P),('top',I),('n',I)]
class Layer(C.Structure): _fields_=[(n,Mat) for n in 'q k v o gate up down'.split()]+[(n,NormW) for n in 'n1 n2 qn kn'.split()]
class Model(C.Structure): _fields_=[('layer',P),('embed',Mat),('head',Mat),('last',NormW)]+[(n,I) for n in 'layers heads kv dim hidden inner vocab maxlen theta threads'.split()]+[('eps',C.c_int64),('pos',I),('copies',I)]+[(n,P) for n in 'sigmoid angle step kc vc ke ve'.split()]+[('scale',C.c_int64),('work',P)]
def full_speed(on=True):
    """Windows 11 parks windowless programs on the slow power-saving cores. Ask it not to, for this program only."""
    if os.name!='nt': return
    class T(C.Structure): _fields_=[('Version',C.c_ulong),('Control',C.c_ulong),('State',C.c_ulong)]
    k=C.WinDLL('kernel32'); k.GetCurrentProcess.restype=P; t=T(1,1 if on else 0,0); return bool(k.SetProcessInformation(P(k.GetCurrentProcess()),4,C.byref(t),C.sizeof(t)))
if os.environ.get('EGYPT_FULL_SPEED','1')!='0': full_speed()
KEYS='blocks gtop gcount opos oraw rowbase rowstart rowgroup'.split(); NAME='model.egypt5'; KIND='EGYPT5_EXACT_1'
def read(path):
    """The converted file: 8-byte header length, a list of names, types, shapes and places, then the raw arrays."""
    with open(path,'rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<10**8: raise SystemExit('not a converted Egyptian model')
        h=json.loads(f.read(n))
    if h.get('kind')!=KIND: raise SystemExit('not a converted Egyptian model')
    m=np.memmap(path,np.uint8,'r'); at=(8+n+63)//64*64
    if len(m)!=at+h['bytes']: raise SystemExit('the converted file is cut short or damaged')
    return h,{k:np.frombuffer(m,d,int(np.prod(q)),at+o).reshape(q) for k,(d,q,o) in h['parts'].items()}
class Egypt:
    def __init__(s,folder,maxlen=512,threads=8):
        s.saved={}; s.info={}; s.parts=None
        if os.path.exists(folder+'/'+NAME): s.head,s.parts=read(folder+'/'+NAME)
        if not s.parts: import torch; from safetensors import safe_open
        c=json.load(open(folder+'/config.json')); s.cfg=c; s.keep=[]; s.bytes=0; s.weights=0
        rope=c.get('rope_scaling') or {}; theta=c.get('rope_theta') or (c.get('rope_parameters') or {}).get('rope_theta')
        if c['model_type']!='qwen3' or c['hidden_act']!='silu' or c.get('attention_bias') or c.get('use_sliding_window') or rope.get('rope_type','default')!='default': raise SystemExit('Only plain Qwen3-type models are supported so far.')
        W={}
        for f in [] if s.parts else sorted(glob.glob(folder+'/*.safetensors')):
            h=safe_open(f,'pt'); W.update({k:h for k in h.keys()})
        def raw(n):
            t=W[n].get_tensor(n)
            if t.dtype!=torch.bfloat16: raise SystemExit(f'{n} is {t.dtype}; this engine takes BF16 weights only.')
            s.weights+=t.numel(); return t.view(torch.int16).numpy().view(np.uint16)
        def hold(a): s.keep.append(a); return p(a)
        def keep(n,**a): s.saved.update({n+'|'+k:v for k,v in a.items()})
        def old(n): return {k:s.parts[n+'|'+k] for k in (KEYS if n+'|blocks' in s.parts else ('sig','down'))}
        def mat(n):
            if s.parts:
                a=old(n); M,k,K=s.head['shapes'][n]; s.weights+=M*k; s.bytes+=sum(v.nbytes for v in a.values()); return Mat(*[hold(a[x]) for x in KEYS],M,K,K//128,0)
            u=raw(n); M,k=u.shape; K=(k+127)//128*128; G=K//128
            if K!=k: w=np.zeros((M,K),np.uint16); w[:,:k]=u
            else: w=np.ascontiguousarray(u)
            b=np.empty(M*G*208,np.uint8); t=np.empty(M*G,np.uint8); g=np.empty(M*G,np.uint8); rb=np.empty(M,np.int16); rs=np.empty(M+1,np.uint32); cap=M*K; o=np.empty(cap,np.uint8); r=np.empty(cap,np.uint16)
            q=L.egypt5_pack(P(p(w)),M,K,P(p(b)),P(p(t)),P(p(g)),P(p(rb)),P(p(rs)),P(p(o)),P(p(r)),C.c_int64(cap)); assert q>=0
            if (rb==32767).any(): raise SystemExit(f'{n}: a row is too wide to run safely')
            o=o[:q+1].copy(); r=r[:q+1].copy(); rg=np.arange(M,dtype=np.uint32)*G; s.bytes+=sum(a.nbytes for a in (b,t,g,rb,rs,o,r,rg))
            s.info[n]=[M,k,K,hashlib.sha256(np.ascontiguousarray(u)).hexdigest()]; keep(n,blocks=b,gtop=t,gcount=g,opos=o,oraw=r,rowbase=rb,rowstart=rs,rowgroup=rg)
            return Mat(hold(b),hold(t),hold(g),hold(o),hold(r),hold(rb),hold(rs),hold(rg),M,K,G,0)
        def norm(n):
            if s.parts: a=old(n); s.weights+=a['sig'].size; return NormW(hold(a['sig']),hold(a['down']),s.head['shapes'][n][0],a['sig'].size)
            u=raw(n).astype(np.int64); e=(u>>7)&255; m=np.where(e>0,(u&127)|128,u&127); e=np.maximum(e,1); top=int(e.max()); s.bytes+=2*len(u)
            sig=np.where(u>>15,-m,m).astype(np.int64); down=(top-e).astype(np.int32); keep(n,sig=sig,down=down); s.info[n]=[top,len(u),0,hashlib.sha256(raw(n).tobytes()).hexdigest()]; s.weights-=len(u)
            return NormW(hold(sig),hold(down),top,len(u))
        n=c['num_hidden_layers']; A=(Layer*n)()
        for i in range(n):
            a=f'model.layers.{i}.'; q=a+'self_attn.'
            A[i]=Layer(*[mat(x+'.weight') for x in (q+'q_proj',q+'k_proj',q+'v_proj',q+'o_proj',a+'mlp.gate_proj',a+'mlp.up_proj',a+'mlp.down_proj')],*[norm(x+'.weight') for x in (a+'input_layernorm',a+'post_attention_layernorm',q+'q_norm',q+'k_norm')])
        E=mat('model.embed_tokens.weight'); H=mat('lm_head.weight') if 'lm_head.weight' in (s.head['shapes'] if s.parts else W) else E; s.keep.append(A)
        s.m=Model(C.cast(A,P),E,H,norm('model.norm.weight'),n,c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'],c['hidden_size'],c['intermediate_size'],E.M,maxlen,int(theta),threads,round(c['rms_norm_eps']*2**64))
        e=L.egypt_start(C.byref(s.m)); assert e==0,('unsupported shape',e)
        s.out=np.empty(E.M,np.int64)
    def close(s):
        if s.m: L.egypt_stop(C.byref(s.m)); s.m=None
    def reset(s): L.egypt_reset(C.byref(s.m))
    def step(s,w,scores=True):
        if L.egypt_step(C.byref(s.m),int(w),P(p(s.out)) if scores else None): raise RuntimeError('out of room')
        return s.out                                     # whole numbers counting 1/2^32
    def say(s,ids,n,stop=()):
        s.reset()
        for i in ids[:-1]: s.step(i,False)
        w=ids[-1]
        for _ in range(n):
            w=int(s.step(w).argmax())
            if w in stop: return
            yield w
def convert(src,dst,log=print):
    """Lossless: every weight is unpacked again from the finished file and compared with the original before this says it worked."""
    if os.path.exists(dst) and os.listdir(dst): raise SystemExit('the output folder is not empty: '+dst)
    if os.path.exists(src+'/'+NAME): raise SystemExit('that model is already converted')
    log('Packing the weights into base-5 digits...'); m=Egypt(src,maxlen=8); left=[n for n in tensor_names(src) if n not in m.info]
    if left: raise SystemExit('this model has parts the engine does not know: '+', '.join(left[:4]))
    parts={}; at=0
    for k,v in m.saved.items(): parts[k]=[v.dtype.str,list(v.shape),at]; at+=(v.nbytes+63)//64*64
    h=json.dumps({'kind':KIND,'bytes':at,'shapes':{n:v[:3] for n,v in m.info.items()},'sha256':{n:v[3] for n,v in m.info.items()},'parts':parts}).encode()
    os.makedirs(dst,exist_ok=True); t=dst+'/'+NAME+'.part'; log('Writing the file...')
    with open(t,'wb') as f:
        f.write(len(h).to_bytes(8,'little')+h); f.write(bytes(-f.tell()%64))
        for v in m.saved.values(): f.write(memoryview(np.ascontiguousarray(v)).cast('B')); f.write(bytes(-v.nbytes%64))
    m.close(); del m; log('Checking every weight against the original...'); check(t); os.replace(t,dst+'/'+NAME)
    for f in os.listdir(src):
        if os.path.isfile(src+'/'+f) and (f.endswith(('.json','.jinja','.model','.txt')) or f.upper().startswith('LICENSE')) and not f.endswith('.index.json'): shutil.copy2(src+'/'+f,dst)
    a=sum(os.path.getsize(f) for f in glob.glob(src+'/*.safetensors')); b=os.path.getsize(dst+'/'+NAME); log(f'Done. {a/1e9:.2f} GB became {b/1e9:.2f} GB ({b/a*100:.0f}%). Every weight matches the original exactly.'); return b
def tensor_names(src):
    from safetensors import safe_open
    return [k for f in sorted(glob.glob(src+'/*.safetensors')) for k in safe_open(f,'np').keys()]
def check(path):
    h,a=read(path)
    for n,(M,k,K) in h['shapes'].items():
        if n+'|sig' in a: g=a[n+'|sig']; e=M-a[n+'|down'].astype(np.int64); v=np.abs(g); w=(np.where(g<0,0x8000,0)|np.where(v>127,e<<7,0)|(v&127)).astype(np.uint16)
        else: w=np.empty((M,K),np.uint16); L.egypt5_unpack(P(p(w)),M,K,*[P(p(a[n+'|'+x])) for x in ('blocks','gtop','gcount','opos','oraw')]); w=np.ascontiguousarray(w[:,:k])
        if hashlib.sha256(w).hexdigest()!=h['sha256'][n]: raise SystemExit('NOT EXACT: '+n)
    return len(h['shapes'])
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='convert': convert(sys.argv[2],sys.argv[3])
    elif len(sys.argv)==3 and sys.argv[1]=='check': print('PASS',check(sys.argv[2]+'/'+NAME),'parts match the original exactly')
    else: print('egypt_model.py convert MODEL_FOLDER NEW_FOLDER | egypt_model.py check FOLDER')
