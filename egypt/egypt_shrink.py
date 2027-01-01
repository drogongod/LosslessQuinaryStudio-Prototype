# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Makes the LOSSY versions, Small and Tiny: a few ternary or base-5 digits for each weight (egypt_small.c).

The weights are rounded one layer at a time. Whatever a weight loses in the rounding spills over to the weights after it,
so the errors cancel out where the model is sensitive. To know where that is, the model reads a few dozen ordinary chats
(learning_chats.json, written by a local model). Making the file uses PyTorch and ordinary numbers; running it does not."""
import os,sys,json,math,time
import egypt_model as E,egypt_small as S
MODES={'small':(9,'two ternary digits'),'tiny':(5,'one base-5 digit')}; WORDS=25       # 25 = two base-5 digits for the word table
CHATS=72; LENGTH=600; BATCH=4
NEED='''Small and Tiny need PyTorch, which is not installed here (about 3 GB). Double-click "Add Small and Tiny.bat" in the program folder once, then try again. Lossless does not need it.'''
try: import torch,torch.nn as nn
except ImportError: torch=None

# ---- rounding one table ----
def width(levels): return 96 if levels%3==0 else 64             # 32 cells of 5 bits: three ternary or two base-5 digits each
def best_scale(W,w,m):
    """For every row the step size that rounds W to -m..m steps with the least error, w = how much each column matters."""
    top=W.abs().amax(1,keepdim=True).clamp_min(1e-9); least=None
    for f in torch.linspace(.25,1.0,31).tolist() if m>1 else torch.linspace(.2,1.0,33).tolist():
        s=top*f/m; e=((torch.round(W/s).clamp(-m,m)*s-W)**2*w).sum(1,keepdim=True)
        if least is None: least,best=e,s
        else: c=e<least; least=torch.where(c,e,least); best=torch.where(c,s,best)
    for _ in range(3): q=torch.round(W/best).clamp(-m,m); d=(q*q*w).sum(1,keepdim=True); best=torch.where(d>0,((q*W*w).sum(1,keepdim=True)/d.clamp_min(1e-20)).abs().clamp_min(1e-9),best)
    return best
def storable(s,top):
    """The nearest scale the file can hold: 16 to 31 sixteenths times one of 16 doublings."""
    hi=math.floor(math.log2(top)); e=torch.floor(torch.log2(s)).clamp(hi-15,hi); return torch.round(s/2**e*16).clamp(16,31)/16*2**e
def few_digits(W,H,levels,rest=False):
    """W: table, H: how its inputs move together (None: all columns alike). -> rounded table, whole numbers, scales.
    rest: also give back what every weight was, counted in its own steps, just before it was rounded (egypt_sleep.py starts from there)"""
    W=W.float().clone(); D=W.device; m=(levels-1)//2; n=W.shape[1]; g=width(levels); Q=torch.zeros_like(W); K=torch.zeros_like(W,dtype=torch.int8); scales=[]
    top=best_scale(W[:,:g],torch.ones(1,min(g,n),device=D),m).max().item()*2
    if H is None:
        for a in range(0,n,g): x=W[:,a:a+g]; s=storable(best_scale(x,torch.ones(1,x.shape[1],device=D),m),top); k=torch.round(x/s).clamp(-m,m); K[:,a:a+g]=k; scales.append(s); Q[:,a:a+g]=k*s
        return Q,K,torch.cat(scales,1)
    R=torch.zeros_like(W) if rest else None
    d=H.diagonal(); d[d<=0]=1; matter=d.clone(); damp=.01*d.mean()
    while True:
        d+=damp; U,bad=torch.linalg.cholesky_ex(H)
        if bad==0: break
        damp*=3
    del H; U=torch.cholesky_inverse(U); U=torch.linalg.cholesky(U,upper=True)
    for a in range(0,n,g):
        b=min(a+g,n); x=W[:,a:b]; s=storable(best_scale(x,matter[a:b][None],m),top); scales.append(s); u=U[a:b,a:b]; spill=torch.zeros_like(x)
        for j in range(b-a):
            at=x[:,j:j+1]/s; q=torch.round(at).clamp(-m,m); K[:,a+j]=q[:,0]; q=q*s
            if rest: R[:,a+j]=at[:,0]
            Q[:,a+j]=q[:,0]; e=(x[:,j]-q[:,0])/u[j,j]; spill[:,j]=e; x[:,j:]-=e[:,None]*u[j,j:][None]
        W[:,b:]-=spill@U[a:b,b:]                                 # nothing is wasted: the rest goes to the columns after it
    return (Q,K,torch.cat(scales,1),R) if rest else (Q,K,torch.cat(scales,1))

# ---- the model, one layer in memory at a time ----
class Stub(nn.Module if torch else object):
    """Stands in for a layer and writes down what it is called with."""
    def __init__(s,layer): super().__init__(); s.seen=None; [setattr(s,a,getattr(layer,a)) for a in ('attention_type','layer_type') if hasattr(layer,a)]
    def forward(s,h,*a,**k): s.seen=(a,k); return h
def open_model(src,names,D,dev):
    from transformers import AutoConfig,AutoModelForCausalLM
    c=json.load(open(src+'/config.json',encoding='utf-8'))
    if D['gemma']: from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig; cfg=Gemma4TextConfig(**dict(c.get('text_config',c),model_type='gemma4_text'))
    else: cfg=AutoConfig.from_pretrained(src)
    cfg._attn_implementation='sdpa'
    with torch.device('meta'): M=AutoModelForCausalLM.from_config(cfg,dtype=torch.bfloat16)
    def get(n): import numpy as np; _,size,raw=names[n]; return torch.from_numpy(np.array(raw)).view(torch.bfloat16).reshape(size).to(dev)
    def fill(part,pre):
        """Give an empty part of the model its original weights."""
        for n,x in [*part.named_parameters(),*((n,x) for n,x in part.named_buffers() if x.is_meta)]:
            at=part; *q,last=n.split('.')
            for a in q: at=getattr(at,a)
            t=get(pre+n)
            if isinstance(x,nn.Parameter): setattr(at,last,nn.Parameter(t,requires_grad=False))
            else: at.register_buffer(last,t)
    B=M.model; layers=B.layers; B.layers=nn.ModuleList()
    if any(b.is_meta for b in B.rotary_emb.buffers()): B.rotary_emb=type(B.rotary_emb)(cfg).to(dev)
    for n,b in list(B.embed_tokens.named_buffers()):
        if b.is_meta: B.embed_tokens.register_buffer(n,torch.tensor(cfg.hidden_size**.5,device=dev),persistent=False)
    fill(B,D['pre']); B.layers=nn.ModuleList(Stub(l) for l in layers); norm=B.norm; B.norm=nn.Identity(); return B,layers,norm,fill,get
def chats(src):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(src); rows=[]; talk=json.load(open(E.HERE+'/learning_chats.json',encoding='utf-8'))
    for r in talk[:-(len(talk)*3//10)]:                          # the last 30% are kept for testing only
        say=[dict(role='user',content=r['q']),dict(role='assistant',content=r['a'])]
        i=tok(tok.apply_chat_template(say,tokenize=False) if tok.chat_template else r['q']+'\n\n'+r['a'],add_special_tokens=False).input_ids
        if len(i)>=LENGTH: rows.append(i[:LENGTH])
    if len(rows)<16: raise SystemExit('the learning chats come out too short with this model\'s words')
    return torch.tensor(rows[:CHATS])
def tables(src,names,D,T,mode,log,ids=None,keep=None):
    """Yields every table as whole numbers and scales, in the order the model uses them."""
    levels,_=MODES[mode]; dev='cuda' if torch.cuda.is_available() else 'cpu'; pre=D['pre']; t0=time.time()
    if dev=='cpu': log('No NVIDIA card found: the processor does the work. For a large model this can take a day.')
    ids=chats(src) if ids is None else ids; log(f'Reading {len(ids)} ordinary chats to learn what matters in this model...'); B,layers,norm,fill,get=open_model(src,names,D,dev); emb=B.embed_tokens.weight
    def rounded(n,W,H,lv):
        """In pieces of 16,384 rows, so a word table fits next to everything else."""
        k=[];s=[]
        for a in range(0,len(W),16384): q,x,y=few_digits(W[a:a+16384],None if H is None else H.clone(),lv); W[a:a+16384]=q.to(W.dtype); k.append(x.cpu()); s.append(y.cpu())
        if keep is not None: keep[n]=W.cpu().clone()
        return n,torch.cat(k).numpy(),torch.cat(s).numpy(),lv
    yield rounded(pre+'embed_tokens.weight',emb.data,None,WORDS)
    X=torch.cat([B(ids[i:i+BATCH].to(dev),use_cache=False).last_hidden_state for i in range(0,len(ids),BATCH)]); seen=[l.seen for l in B.layers]; B.embed_tokens.to('cpu')
    def run(l,k,out=None):
        for i in range(0,len(X),BATCH):
            y=l(X[i:i+BATCH],*seen[k][0],**seen[k][1]); y=y[0] if isinstance(y,tuple) else y
            if out is not None: out[i:i+BATCH]=y
    def inputs(part,go):
        """How the inputs of a table move together, over all the chats."""
        n=part.in_features; H=torch.zeros(n,n,device=dev)
        def note(_,a,out): x=a[0].flatten(0,-2).float(); H.addmm_(x.T,x)
        h=part.register_forward_hook(note); go(); h.remove(); return H.div_(ids.numel())
    for k,l in enumerate(layers):
        l.eval(); fill(l,f'{pre}layers.{k}.'); lin={n.split('.')[-1]:(n,m) for n,m in l.named_modules() if isinstance(m,nn.Linear)}
        for G in (('q_proj','k_proj','v_proj'),('o_proj',),('gate_proj','up_proj'),('down_proj',)):       # tables with the same input together
            G=[lin[n] for n in G if n in lin]; H=inputs(G[0][1],lambda: run(l,k))
            for n,m in G: yield rounded(f'{pre}layers.{k}.{n}.weight',m.weight.data,H,levels)
            del H
            if dev=='cuda': torch.cuda.empty_cache()
        Y=torch.empty_like(X); run(l,k,Y); X=Y; l.to('meta'); left=(time.time()-t0)/(k+1)*(len(layers)-k-1)
        log(f'  {k+1} of {len(layers)} parts'+(f', about {left/60:.0f} minutes left' if left>90 else ''))
    if 'lm_head.weight' in T and not S.twice(names,T):           # an output table of its own: finer digits, like the word table
        B.embed_tokens=None; W=get('lm_head.weight'); x=norm(X).flatten(0,-2).float(); H=x.T@x/len(x); yield rounded('lm_head.weight',W,H,WORDS)

def shrink(src,dst,mode,log=print,ids=None,keep=None,sleep=False):
    """sleep: practise being the original after the rounding (egypt_sleep.py). The same size, closer to the original, and it takes longer."""
    if torch is None: raise SystemExit(NEED)
    src,dst,half,D,T,N,names,_=E.examine(src,dst,.4); size=sum(os.path.getsize(src+'/'+f) for f in os.listdir(src) if f.endswith('.safetensors')); t=time.time()
    log(f'Making the {mode.capitalize()} version: {MODES[mode][1]} a weight. This is LOSSY: most of each weight is rounded away.')
    if sleep and not torch.cuda.is_available(): log('Sleep needs an NVIDIA graphics card. This copy is made without it.'); sleep=False
    if sleep: import egypt_sleep; log('With sleep: after the rounding it practises being the original. The size stays the same. For a 12B model this adds about 20 minutes on a fast card.')
    try:
        with torch.no_grad(): S.write(half,D,T,N,names,egypt_sleep.tables(src,names,D,T,mode,log,ids) if sleep else tables(src,names,D,T,mode,log,ids,keep))
        log('Checking the finished file...'); E.check(half); os.replace(half,dst+'/'+E.NAME)
    except BaseException as e:
        if os.path.exists(half): os.remove(half)
        if isinstance(e,torch.cuda.OutOfMemoryError): raise SystemExit('the graphics card has too little free memory for this model. Close other programs that use it and try again.'+(' Or turn sleep off: that needs less.' if sleep else ''))
        raise
    b=E.finish(src,dst); log(f'Done in {(time.time()-t)/60:.0f} minutes. {size/1e9:.2f} GB became {b/1e9:.2f} GB ({b/size*100:.0f}%). This copy is lossy; keep the original or a lossless copy if you need the exact weights.'); return b
