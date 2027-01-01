# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Runs Qwen3- and Gemma-4-type BF16 models entirely in Egyptian whole-number math (egypt_model.c).
Python here only loads files, hands over whole numbers and prints words; it does no model math."""
import os,sys,glob,json,time,shutil,hashlib,ctypes as C,numpy as np
VERSION='1.1.0'
THREADS=min(24,os.cpu_count() or 1); HERE=os.path.dirname(os.path.abspath(__file__)); EXT='.dll' if os.name=='nt' else '.so'
def usable():
    """Why the engine can not start on this computer, or nothing if it can."""
    if not os.path.exists(HERE+'/egypt_engine'+EXT): return 'The engine file egypt_engine'+EXT+' is missing. Download the ready-to-run zip from the Releases page, or run '+('build.bat' if os.name=='nt' else 'build.sh')+' in the egypt folder.'
    if os.name=='nt': ok=C.WinDLL('kernel32').IsProcessorFeaturePresent(40)      # 40 = AVX2
    else:
        try: ok=all(w in open('/proc/cpuinfo').read() for w in ('avx2','bmi2'))
        except OSError: ok=True
    return '' if ok else 'This processor is too old: the engine needs AVX2 (most Intel processors since 2013 and AMD since 2015).'
if usable(): raise SystemExit(usable())
L=C.CDLL(HERE+'/egypt_engine'+EXT); L.egypt5t_begin()
P=C.c_void_p; I=C.c_int32; p=lambda a:a.ctypes.data_as(P).value
class Mat(C.Structure): _fields_=[(n,P) for n in 'blocks top spill deep spillat deepat base low'.split()]+[(n,I) for n in 'M K S C'.split()]+[('card',P),('there',C.c_int64),('small',P)]
class Small(C.Structure): _fields_=[('data',P)]+[(n,I) for n in 'M K S G digits planes wide low'.split()]+[('card',P)]
class NormW(C.Structure): _fields_=[('sig',P),('down',P),('top',I),('n',I)]
class Layer(C.Structure): _fields_=[(n,Mat) for n in 'q k v o gate up down'.split()]+[(n,NormW) for n in 'n1 n2 qn kn vn after1 after2'.split()]+[(n,I) for n in 'kv dim kind window shrink shrinkdown'.split()]
class Model(C.Structure): _fields_=[('layer',P),('embed',Mat),('head',Mat),('last',NormW)]+[(n,I) for n in 'layers heads hidden inner vocab maxlen threads gelu'.split()]+[(n,I*2) for n in 'theta span turning'.split()]+[(n,I) for n in 'rootscale cap wordscale spare'.split()]+[('eps',C.c_int64),('pos',I),('spare2',I)]+[(n,P) for n in 'curve angle step kc vc ke ve'.split()]+[('scale',C.c_int64*2),('word',C.c_int64),('cap2',C.c_int64),('work',P)]
class Card:
    """The optional graphics card engine (egypt_card.cu). It gives the same whole numbers as the processor."""
    SPARE=200*2**20                                          # left free for the screen and other programs
    def __init__(s,rows,K,want):
        s.on=False; s.held=[]; s.why=''; s.keep=0;               # keep = bytes to leave for the rest of the model
        f=HERE+'/egypt_card'+EXT
        if not os.path.exists(f): s.why='the graphics card engine is not built'; return
        try: s.L=C.CDLL(f)
        except OSError: s.why='the graphics card engine could not start'; return
        s.L.card_free.restype=C.c_int64; s.L.card_load.restype=P; s.L.card_load.argtypes=[P,I]+[P]*7; s.L.card_drop.argtypes=[P]; s.L.card_error.restype=C.c_char_p
        if s.L.card_open(C.c_int64(rows),K,C.c_int64(want),C.c_int64(s.SPARE)): s.L.card_close(); s.why='no usable NVIDIA graphics card, or its memory is full'; return
        s.on=True; L.egypt5t_card(C.cast(s.L.card_begin,P),C.cast(s.L.card_end,P))
    def small(s,groups,rows):
        """Room for the inputs and answers of tables in the small format."""
        if not s.on: return
        s.L.card_small_load.restype=P; s.L.card_small_size.restype=C.c_int64
        if s.L.card_small_open(groups,C.c_int64(rows)): s.close(); s.why='the graphics card has too little memory'; return
        L.small_card(*[C.cast(getattr(s.L,'card_small_'+n),P) for n in ('in','ups','begin','end')])
    def load_small(s,t):
        if not s.on: return 0
        t.card=s.L.card_small_load(C.byref(t))
        if t.card: s.held.append(t.card)
        return 1 if t.card else 0
    def load(s,t,size):
        """Copy one table to the card, or as many of its strips as there is room for; the rest stays with the processor. Returns the share on the card."""
        if not s.on: return 0
        whole=t; n=min(t.S,max(0,s.L.card_free()-s.keep-2**16)*t.S*100//(size*102)); n=n if n==t.S else n//32*32
        if n<=0: return 0
        t=Mat.from_buffer_copy(whole); t.S=n; t.M=min(t.M,n*32)
        cols=1024                                            # big tables: few long jobs; small ones: enough short jobs to keep the card busy
        while cols>128 and t.S*((t.K+cols-1)//cols)<1800: cols//=2
        jobs=t.S*((t.K+cols-1)//cols); word=np.empty(jobs+1,np.int64); at=np.empty(jobs+1,np.int64); L.egypt5t_lay(C.byref(t),cols,None,None,None,P(p(word)),None,None,P(p(at)))
        body=np.empty(t.S*t.K*40,np.uint8); top=np.empty(t.S*(t.K//64),np.uint8); more=np.zeros(int(word[-1])+1,np.uint32); far=np.zeros(int(at[-1])+1,np.uint16); ex=np.zeros(len(far),np.uint8)
        a=[P(p(x)) for x in (body,top,more,word,far,ex,at)]; L.egypt5t_lay(C.byref(t),cols,*a); t.card=s.L.card_load(C.cast(C.byref(t),P),cols,*a)
        if not t.card: return 0
        s.held.append(t.card); whole.card=t.card; whole.there=n; return n/whole.S
    def close(s):
        if not s.on: return
        L.egypt5t_card(None,None); L.small_card(None,None,None,None); s.on=False
        for h in s.held: s.L.card_drop(h)
        s.L.card_close()
def full_speed(on=True):
    """Windows 11 parks windowless programs on the slow power-saving cores. Ask it not to, for this program only."""
    if os.name!='nt': return
    class T(C.Structure): _fields_=[('Version',C.c_ulong),('Control',C.c_ulong),('State',C.c_ulong)]
    k=C.WinDLL('kernel32'); k.GetCurrentProcess.restype=P; t=T(1,1 if on else 0,0); return bool(k.SetProcessInformation(P(k.GetCurrentProcess()),4,C.byref(t),C.sizeof(t)))
if os.environ.get('EGYPT_FULL_SPEED','1')!='0': full_speed()
KEYS='blocks top spill deep spillat deepat base low'.split(); NAME='model.egypt5'; KIND='EGYPT5_EXACT_2'; SMALL='EGYPT_SMALL_1'
def shape(M,k): K=(k+127)//128*128; return M,K,(M+31)//32,(K+1023)//1024
def pack(u):
    """BF16 bits -> the arrays of one table (egypt5t.c). Exact."""
    u=np.ascontiguousarray(u); M,k=u.shape; _,K,S,c=shape(M,k); a=dict(top=np.empty(S*(K//64),np.uint8),spillat=np.empty(S*c+1,np.int64),deepat=np.empty(S*c+1,np.int64),base=np.empty(S,np.int16),low=np.empty(S,np.int16)); q=[P(p(a[x])) for x in ('spillat','deepat','base','low')]
    bad=L.egypt5t_pack(P(p(u)),M,k,None,P(p(a['top'])),None,None,*q)
    if bad: raise SystemExit('the weights hold infinity or not-a-number' if bad==1 else 'weights too far apart in size to run safely')
    a.update(blocks=np.empty(S*K*40,np.uint8),spill=np.zeros(int(a['spillat'][-1])+16,np.uint8),deep=np.empty(int(a['deepat'][-1])+1,np.uint8)); a['deep'][-1]=0
    L.egypt5t_pack(P(p(u)),M,k,P(p(a['blocks'])),P(p(a['top'])),P(p(a['spill'])),P(p(a['deep'])),*q); return {x:a[x] for x in KEYS}
def small_table(d,M,k,how): digits,planes,wide,low=how; G=-(-k//wide); return Small(p(d),M,k,-(-M//32),G,digits,planes,wide,low)
def table(a,M,k): return Mat(*[p(a[x]) for x in KEYS],*shape(M,k))
def read(path):
    """The converted file: 8-byte header length, a list of names, types, shapes and places, then the raw arrays."""
    with open(path,'rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<10**8: raise SystemExit('not a converted Egyptian model')
        h=json.loads(f.read(n))
    if h.get('kind')=='EGYPT5_EXACT_1': raise SystemExit('this file is in the older, larger format; please convert the original model again')
    if h.get('kind') not in (KIND,SMALL): raise SystemExit('not a converted Egyptian model')
    m=np.memmap(path,np.uint8,'r'); at=(8+n+63)//64*64
    if len(m)!=at+h['bytes']: raise SystemExit('the converted file is cut short or damaged')
    return h,{k:np.frombuffer(m,d,int(np.prod(q)),at+o).reshape(q) for k,(d,q,o) in h['parts'].items()}
def bf16_parts(u):
    """Sign x size and exponent of ordinary BF16 numbers, as whole numbers."""
    u=u.astype(np.int64); e=(u>>7)&255; m=np.where(e>0,(u&127)|128,u&127); return np.where(u>>15,-m,m),np.maximum(e,1)
def gemma_layers(t,stop):
    """Newer Transformers versions list the full-attention layers' own sizes one by one (per_layer_config). Turn that into the older form."""
    own=t.get('per_layer_config') or {}
    if not own: return t
    full=[i for i,k in enumerate(t['layer_types']) if k=='full_attention']; kinds={json.dumps(v,sort_keys=True) for v in own.values()}
    if sorted(map(int,own))!=full or len(kinds)!=1 or set(own[str(full[0])])-{'head_dim','num_key_value_heads'}: stop('its layers differ in a way this engine does not know')
    v=own[str(full[0])]; return dict(t,global_head_dim=v.get('head_dim',t['head_dim']),num_global_key_value_heads=v.get('num_key_value_heads',t['num_key_value_heads']))
def design(c):
    """What the engine needs to know about a model, from its config.json. Refuses designs it does not know."""
    stop=lambda why: (_ for _ in ()).throw(SystemExit('Only plain Qwen3-type and Gemma-4-type models are supported so far ('+why+').'))
    if c.get('model_type')=='qwen3':
        if c.get('per_layer_config'): stop('its layers differ from each other')
        rope=c.get('rope_scaling') or {}; theta=c.get('rope_theta') or (c.get('rope_parameters') or {}).get('rope_theta'); d=c['head_dim']
        if c['hidden_act']!='silu' or c.get('attention_bias') or c.get('use_sliding_window') or rope.get('rope_type','default')!='default': stop('unusual settings')
        return dict(c=c,pre='model.',gemma=False,layers=[(c['num_key_value_heads'],d,0,0)]*c['num_hidden_layers'],theta=(int(theta),0),span=(d,0),turning=(d//2,0))
    if c.get('model_type') in ('gemma4_unified','gemma4','gemma4_text','gemma4_unified_text'):
        t=gemma_layers(c.get('text_config') or c,stop); r=t['rope_parameters']; f,w=r['full_attention'],r['sliding_attention']; d,g=t['head_dim'],t.get('global_head_dim') or t['head_dim']
        if t['hidden_activation']!='gelu_pytorch_tanh' or t.get('attention_bias') or t.get('enable_moe_block') or t.get('num_kv_shared_layers') or t.get('hidden_size_per_layer_input') or not t.get('attention_k_eq_v') or w['rope_type']!='default' or f['rope_type']!='proportional' or f.get('factor',1)!=1 or t.get('use_bidirectional_attention')=='all': stop('this Gemma has extra parts')
        cap=t.get('final_logit_softcapping') or 0
        if cap!=int(cap): stop('unusual score cap')
        return dict(c=t,pre='model.language_model.' if 'text_config' in c else 'model.',gemma=True,cap=int(cap),layers=[(t.get('num_global_key_value_heads') or t['num_key_value_heads'],g,1,0) if k=='full_attention' else (t['num_key_value_heads'],d,0,t['sliding_window']) for k in t['layer_types']],
            theta=(int(w['rope_theta']),int(f['rope_theta'])),span=(d,g),turning=(d//2,int(f.get('partial_rotary_factor',1)*g//2)))
    stop('this one is '+str(c.get('model_type')))
def fits(D):
    """The same limits egypt_start checks, asked before hours of converting instead of after."""
    c=D['c']; h=c['num_attention_heads']; power=lambda n: n>0 and n&(n-1)==0
    ok=not (c['hidden_size']|c['intermediate_size'])&127 and h<=256 and all(h%kv==0 and power(h//kv) and d%32==0 and d<=512 for kv,d,_,_ in D['layers'])
    if not ok: raise SystemExit('this model has a size the engine can not run (layer widths must be multiples of 128)')
    return D
def needed(D):
    """Name of every table and norm the engine runs."""
    a='self_attn.'; tab=[a+x for x in ('q_proj','k_proj','v_proj','o_proj')]+['mlp.gate_proj','mlp.up_proj','mlp.down_proj']; g=D['gemma']
    nor=['input_layernorm','pre_feedforward_layernorm' if g else 'post_attention_layernorm',a+'q_norm',a+'k_norm']+(['post_attention_layernorm','post_feedforward_layernorm'] if g else [])
    q=lambda i,x:f"{D['pre']}layers.{i}.{x}"; L=range(len(D['layers']))
    T=[D['pre']+'embed_tokens.weight']+[q(i,x)+'.weight' for i in L for x in tab if not (x==a+'v_proj' and g and D['layers'][i][2])]
    return T,[D['pre']+'norm.weight']+[q(i,x)+'.weight' for i in L for x in nor]+[q(i,'layer_scalar') for i in L if g]
class Egypt:
    def __init__(s,folder,maxlen=512,threads=8,card=False):
        if not os.path.exists(folder+'/'+NAME): raise SystemExit('this folder holds no converted model: '+folder)
        s.head,s.parts=read(folder+'/'+NAME); D=design(json.load(open(folder+'/config.json',encoding='utf-8'))); c=D['c']; s.cfg=c; s.keep=[]; s.bytes=0; s.weights=0; done={}; q='self_attn.'
        sh=[v for v in s.head['shapes'].values() if len(v)==3]; most=max(128,max(v[2] for v in sh)); s.card=None; s.on_card=0
        if card: s.card=Card(max(max(v[0] for v in sh),2*c['intermediate_size'],3*max(kv*d for kv,d,_,_ in D['layers']),*[c['num_attention_heads']*d+2*kv*d for kv,d,_,_ in D['layers']])+1024,most,int(sum(s.parts[n+'|'+k].nbytes for n in s.head['shapes'] if n+'|blocks' in s.parts for k in KEYS)*1.03)+2**17*len(sh)+s.room(D,maxlen)+sum((v[0]+31)//32*-(-v[1]//w)*(32+640*pl)+512 for n,(dg,pl,w,_) in (s.head.get('small') or {}).items() for v in [s.head['shapes'][n]]))
        few=s.head.get('small') or {}
        if s.card and few: s.card.small(max(-(-s.head['shapes'][n][1]//v[2]) for n,v in few.items())+1,max(max(v[0] for v in sh),2*c['intermediate_size']+256,*[c['num_attention_heads']*d+2*kv*d+256 for kv,d,_,_ in D['layers']])+1024)
        def hold(a): s.keep.append(a); return p(a)
        def mat(n):
            n=s.head['same'].get(n,n)
            if n in few and n not in done:
                a=s.parts[n+'|small']; M,k,_=s.head['shapes'][n]; t=small_table(a,M,k,few[n]); s.weights+=M*k; s.bytes+=a.nbytes; s.keep+=[a,t]; done[n]=Mat(M=M,K=t.G*t.wide,small=C.addressof(t))
                if s.card: s.on_card+=a.nbytes*s.card.load_small(t)
            if n not in done:
                a={k:s.parts[n+'|'+k] for k in KEYS}; M,k,_=s.head['shapes'][n]; s.weights+=M*k; s.bytes+=sum(v.nbytes for v in a.values()); s.keep.append(a); t=done[n]=table(a,M,k); size=sum(v.nbytes for v in a.values())
                if s.card: s.on_card+=int(size*s.card.load(t,size))
            return done[n]
        def norm(n,size=0):
            if n is None:
                if not size: return NormW()
                sig=np.full(size,128,np.int64); down=np.zeros(size,np.int32); top=127                       # a norm without weights: all ones
            elif n+'|raw' in s.parts: sig,e=bf16_parts(s.parts[n+'|raw'].reshape(-1)); top=int(e.max()); down=(top-e).astype(np.int32); sig=np.ascontiguousarray(sig); s.weights+=len(sig)
            else: sig,down,top=s.parts[n+'|sig'],s.parts[n+'|down'],s.head['shapes'][n][0]; s.weights+=sig.size
            return NormW(hold(sig),hold(down),top,len(sig))
        A=(Layer*len(D['layers']))()
        for i,(kv,d,kind,window) in enumerate(D['layers']):
            a=f"{D['pre']}layers.{i}."; w=lambda x:a+x+'.weight'; g=D['gemma']; sh=(0,0)
            if g: m,e=bf16_parts(s.parts[a+'layer_scalar|raw'].reshape(-1)); sh=(int(m[0]),134-int(e[0])); assert m[0]>0
            A[i]=Layer(*[mat(w(x)) if x!=q+'v_proj' or not (g and kind) else Mat() for x in (q+'q_proj',q+'k_proj',q+'v_proj',q+'o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')],
                norm(w('input_layernorm')),norm(w('pre_feedforward_layernorm' if g else 'post_attention_layernorm')),norm(w(q+'q_norm')),norm(w(q+'k_norm')),norm(None,d if g else 0),
                norm(w('post_attention_layernorm') if g else None),norm(w('post_feedforward_layernorm') if g else None),kv,d,kind,window,*sh)
        if s.card: s.card.keep=s.room(D,maxlen)                  # the word table comes last and may stay with the processor; the layers must not
        E=mat(D['pre']+'embed_tokens.weight'); H=mat('lm_head.weight') if 'lm_head.weight' in s.head['shapes'] else E; s.keep.append(A); g=int(D['gemma']); pair=lambda x:(I*2)(*D[x])
        s.m=Model(C.cast(A,P),E,H,norm(D['pre']+'norm.weight'),len(D['layers']),c['num_attention_heads'],c['hidden_size'],c['intermediate_size'],E.M,maxlen,threads,g,pair('theta'),pair('span'),pair('turning'),1-g,D.get('cap',0),g,0,round(c['rms_norm_eps']*2**64))
        e=L.egypt_start(C.byref(s.m)); assert e==0,('unsupported shape',e); s.whole=False
        if s.card and s.card.on: s.whole=L.egypt_whole(C.byref(s.m),C.cast(s.card.L.card_model_start,P),C.cast(s.card.L.card_model_step,P))==0
        s.out=np.empty(E.M,np.int64)
        if s.on_card and s.on_card>.99*s.bytes: s.m.threads=min(threads,8)       # everything fits on the card: more threads only add heat
    @staticmethod
    def room(D,maxlen):
        """Bytes the card needs besides the tables to run the whole model (card_model_room, rounded up)."""
        c=D['c']; big=max(c['hidden_size'],c['intermediate_size'])+8192
        return sum((min(w or maxlen,maxlen)+31)//32*32*kv*(4*d+4)+512 for kv,d,_,w in D['layers'])+big*80+c['num_attention_heads']*(maxlen+32)*8+c['vocab_size']*9+(len(D['layers'])*7+1)*(c['hidden_size']+1024)*12+2**22
    def digits(s):
        """How the weights are stored, in words."""
        few={(d,n) for x,(d,n,_,_) in (s.head.get('small') or {}).items() if 'embed' not in x and 'lm_head' not in x}
        return 'lossless, every bit of the original in base 5' if not few else 'lossy: '+', '.join(f"{'one' if n==1 else 'two'} {'ternary' if d==3 else 'base-5'} digit{'s' if n>1 else ''} a weight" for d,n in sorted(few))
    def where(s):
        """Where the weights are, in words."""
        if not s.card: return 'Runs on the processor.'
        if not s.on_card: return f'Runs on the processor: {s.card.why or "no room on the graphics card"}.'
        return 'Runs on the graphics card.' if s.on_card>.99*s.bytes else f'Runs on the graphics card ({s.on_card/1e9:.1f} of {s.bytes/1e9:.1f} GB); the processor does the rest at the same time.'
    def close(s):
        if s.m: L.egypt_whole(None,None,None); L.egypt_stop(C.byref(s.m)); s.m=None
        if s.card: s.card.close()
    def reset(s): L.egypt_reset(C.byref(s.m))
    def next(s,w,never=()):
        """One word in, the likeliest next word out. never: words that must not come out (picture and sound markers)."""
        n=L.egypt_next(C.byref(s.m),int(w),P(p(s.out)))
        if n<0: raise RuntimeError('out of room' if s.m.pos>=s.m.maxlen else 'the graphics card stopped working: '+(s.card.L.card_error().decode() if s.card else ''))
        if n in never: L.egypt_back(C.byref(s.m)); g=s.step(w); g[list(never)]=-2**62; n=int(g.argmax())      # rare: look at all the scores of the same word again
        return n
    def step(s,w,scores=True):
        e=L.egypt_step(C.byref(s.m),int(w),P(p(s.out)) if scores else None)
        if e: raise RuntimeError('out of room' if e==1 else 'the graphics card stopped working: '+s.card.L.card_error().decode())
        return s.out                                     # whole numbers counting 1/2^32
    def say(s,ids,n,stop=()):
        s.reset()
        for i in ids[:-1]: s.step(i,False)
        w=ids[-1]
        for _ in range(n):
            w=s.next(w)
            if w in stop: return
            yield w
def launchers(folder):
    """Two files to double-click in the model's folder: one for each engine. Same answers from both."""
    if os.name!='nt': return
    for name,flag in (('Chat on the processor','--cpu'),('Chat on the graphics card','--card')):
        with open(folder+'/'+name+'.bat','w',encoding='utf-8',newline='\r\n') as f: f.write(f'@echo off\nchcp 65001 >nul\ntitle {name}\n"{sys.executable}" "{HERE}{os.sep}egypt_chat.py" "%~dp0." {flag}\npause\n')
def open_safetensors(path):
    """Name -> (number type, shape, raw bytes) of every part. Reads the original file directly and never writes to it."""
    with open(path,'rb') as f: n=int.from_bytes(f.read(8),'little'); h=json.loads(f.read(n)) if 0<n<10**9 else {}
    m=np.memmap(path,np.uint8,'r')
    return {k:(v['dtype'],v['shape'],m[8+n+v['data_offsets'][0]:8+n+v['data_offsets'][1]]) for k,v in h.items() if k!='__metadata__'}

def examine(src,dst,share=.8):
    """Everything that can be refused is refused here, before the long work starts. share = size of the result against the original, at most.
    -> both folders, the unfinished file's name, the design, tables, norms, name -> part, and parts the engine does not run"""
    src=os.path.abspath(src); dst=os.path.abspath(dst); half=dst+'/'+NAME+'.part'
    if not os.path.isdir(src): raise SystemExit('there is no such folder: '+src)
    if os.path.exists(src+'/'+NAME): raise SystemExit('that model is already converted')
    files=sorted(glob.glob(glob.escape(src)+'/*.safetensors'))
    if not files: raise SystemExit('that folder has no .safetensors files. GGUF, .bin and .pt models can not be converted; get the original safetensors version.')
    if not os.path.exists(src+'/config.json'): raise SystemExit('that folder has no config.json; download the whole model folder, not just the weights')
    if os.path.exists(dst) and set(os.listdir(dst))-{NAME+'.part'}: raise SystemExit('the output folder is not empty: '+dst)
    try: D=fits(design(json.load(open(src+'/config.json',encoding='utf-8'))))
    except (KeyError,ValueError) as e: raise SystemExit(f'config.json is damaged or in a form this version does not know ({e})')
    T,N=needed(D); names={}
    for f in files:
        try: names.update(open_safetensors(f))
        except (ValueError,KeyError): raise SystemExit('this file is damaged or not finished downloading: '+f)
    if 'lm_head.weight' in names: T.append('lm_head.weight')
    elif not (D['c'].get('tie_word_embeddings',False)): raise SystemExit('this model has no output table')
    miss=[n for n in T+N if n not in names]
    if miss: raise SystemExit('this model lacks parts the engine needs: '+', '.join(miss[:4]))
    c=D['c']; H=c['hidden_size']; h=c['num_attention_heads']                      # do the settings and the real tables agree?
    for i,(kv,d,_,_) in enumerate(D['layers']):
        for part,want in (('self_attn.q_proj',[h*d,H]),('self_attn.k_proj',[kv*d,H]),('self_attn.o_proj',[H,h*d]),('mlp.up_proj',[c['intermediate_size'],H])):
            n=f"{D['pre']}layers.{i}.{part}.weight"
            if list(names[n][1])!=want: raise SystemExit(f'{n} is {names[n][1]} but config.json says {want}')
    spare=[n for n in names if n not in set(T+N)]; strange=[n for n in spare if D['pre']+'layers.' in n]
    if strange: raise SystemExit('this model has parts the engine does not know: '+', '.join(strange[:4]))
    other=[n for n,(kind,_,_) in names.items() if kind!='BF16']
    if other: raise SystemExit(f'{other[0]} is stored as {names[other[0]][0]}; this engine takes BF16 weights only.')
    size=sum(os.path.getsize(f) for f in files); os.makedirs(dst,exist_ok=True); free=shutil.disk_usage(dst).free
    if free<size*share: raise SystemExit(f'not enough disk space: about {size*share/1e9:.0f} GB is needed and {free/1e9:.0f} GB is free')
    return src,dst,half,D,T,N,names,spare
def finish(src,dst):
    """Copy the settings and the words next to the finished model, and add the launchers."""
    for f in os.listdir(src):
        if os.path.isfile(src+'/'+f) and (f.endswith(('.json','.jinja','.model','.txt')) or f.upper().startswith(('LICENSE','NOTICE'))) and not f.endswith('.index.json') and f!='MANIFEST.json': shutil.copy2(src+'/'+f,dst)
    launchers(dst); return os.path.getsize(dst+'/'+NAME)
def convert(src,dst,log=print):
    """Lossless: every number is unpacked again from the finished file and compared with the original before this says it worked.
    Works part by part, so a model larger than the free memory can be converted. Parts the engine does not run (pictures, sound) are kept exactly too."""
    src,dst,half,D,T,N,names,spare=examine(src,dst); size=sum(os.path.getsize(f) for f in glob.glob(glob.escape(src)+'/*.safetensors'))
    try: write(names,T,spare,half,log); log('Checking every number against the original...'); check(half); os.replace(half,dst+'/'+NAME)
    except BaseException:                                                        # stopped or failed: leave nothing half-made behind
        if os.path.exists(half): os.remove(half)
        raise
    b=finish(src,dst)
    log(f'Done. {size/1e9:.2f} GB became {b/1e9:.2f} GB ({b/size*100:.0f}%). Every weight matches the original exactly. You have a lossless one-to-one conversion.'); return b

def write(names,T,spare,path,log):
    """Pack every part into one file (layout: see FORMAT.md)."""
    parts={}; shapes={}; sha={}; same={}; seen={}; at=0; room=(4096+1100*len(names)+63)//64*64-8; wanted=set(T); odd=set(spare)
    log(f'Packing {len(names)} parts into base-5 digits...'); told=time.time()
    with open(path,'wb') as f:
        f.write(bytes(8+room))                                                   # the list of parts goes here at the end
        for i,(n,(_,size,raw)) in enumerate(names.items()):
            u=np.ascontiguousarray(raw).view(np.uint16).reshape(size); d=hashlib.sha256(u).hexdigest(); sha[n]=d
            if n in wanted or u.ndim==2 and n in odd:
                M,k=u.shape; shapes[n]=[M,k,shape(M,k)[1]]
                if d in seen and shapes[seen[d]]==shapes[n]: same[n]=seen[d]; continue
                try: a=pack(u); seen[d]=n
                except SystemExit as e:
                    if n in wanted: raise SystemExit(f'{n}: {e}')
                    a={'raw':u}
            else: shapes[n]=list(u.shape); a={'raw':u}
            for k,v in a.items(): parts[n+'|'+k]=[v.dtype.str,list(v.shape),at]; f.write(memoryview(np.ascontiguousarray(v)).cast('B')); f.write(bytes(-v.nbytes%64)); at+=(v.nbytes+63)//64*64
            del u,a
            if time.time()-told>3: told=time.time(); log(f'  {i+1} of {len(names)} parts')
        h=json.dumps({'kind':KIND,'bytes':at,'same':same,'shapes':shapes,'sha256':sha,'not_run':spare,'parts':parts}).encode()
        if len(h)>room: raise SystemExit('too many parts for the list')
        f.seek(0); f.write(room.to_bytes(8,'little')+h.ljust(room))
    if spare: log(f'{len(spare)} parts for pictures, sound or other extras are kept exactly, but this engine does not run them.')

def check(path):
    h,a=read(path)
    if h['kind']==SMALL:
        for n,v in a.items():
            if hashlib.sha256(np.ascontiguousarray(v)).hexdigest()!=h['sha256'][n]: raise SystemExit('DAMAGED: '+n)
        return len(a)
    for n in h['shapes']:
        if n+'|raw' in a: w=a[n+'|raw']
        elif n+'|sig' in a: M=h['shapes'][n][0]; g=a[n+'|sig']; e=M-a[n+'|down'].astype(np.int64); v=np.abs(g); w=(np.where(g<0,0x8000,0)|np.where(v>127,e<<7,0)|(v&127)).astype(np.uint16)
        else: M,k,_=h['shapes'][n]; q=h['same'].get(n,n); w=np.empty((M,k),np.uint16); L.egypt5t_unpack(C.byref(table({x:a[q+'|'+x] for x in KEYS},M,k)),P(p(w)),k)
        if hashlib.sha256(w).hexdigest()!=h['sha256'][n]: raise SystemExit('NOT EXACT: '+n)
    return len(h['shapes'])
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    if len(sys.argv)==4 and sys.argv[1]=='convert': convert(sys.argv[2],sys.argv[3])
    elif len(sys.argv) in (4,5) and sys.argv[1] in ('small','tiny') and sys.argv[4:] in ([],['--sleep'],['--no-sleep']): import egypt_shrink; egypt_shrink.shrink(sys.argv[2],sys.argv[3],sys.argv[1],sleep='--no-sleep' not in sys.argv and ('--sleep' in sys.argv or sys.argv[1]=='tiny'))
    elif len(sys.argv)==3 and sys.argv[1]=='check': print('PASS',check(sys.argv[2]+'/'+NAME),'parts are intact, bit for bit')
    elif len(sys.argv)==3 and sys.argv[1]=='launchers': launchers(sys.argv[2]); print('ok')
    else: print('egypt_model.py convert MODEL_FOLDER NEW_FOLDER   losslessly convert a Qwen3 or Gemma 4 model\negypt_model.py small MODEL_FOLDER NEW_FOLDER     lossy, two ternary digits a weight (needs PyTorch)\negypt_model.py tiny MODEL_FOLDER NEW_FOLDER      lossy, one base-5 digit a weight (needs PyTorch)\n    add --sleep or --no-sleep: practise being the original afterwards. Tiny sleeps unless told not to, Small only when asked\negypt_model.py check FOLDER                  check that a converted model is intact\negypt_model.py launchers FOLDER              write double-click chat files into its folder (Windows)')
