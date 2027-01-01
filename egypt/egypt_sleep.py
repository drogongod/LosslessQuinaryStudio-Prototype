# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Sleep for the lossy versions: a nap for every layer, then a healing sleep for the last few. The file stays exactly as big.

The nap: right after a layer is rounded it practises giving the ORIGINAL layer's answer. Digits may move, scales may not.
The healing sleep: the last layers practise together, and the next word itself is the judge.
Both learn by the carry rule, which is what lets a 12B model practise on a 16 GB card: every weight is its digit and one small
leftover, two whole numbers in one byte each. Push collects in the leftover; when half a step has built up, the digit moves one
step, and only what that move used is taken off. Nothing is wasted. The usual way needs twelve extra bytes for each weight.
A change is only kept when chats that were not practised on get better. If nothing gets better, nothing changes."""
import json,math,time
import egypt_model as E,egypt_small as S,egypt_shrink as H
torch=H.torch
if torch: import torch.nn as nn,torch.nn.functional as F; from torch.func import functional_call
CHATS=136; CHECK=12; BATCH=4                                     # CHECK: this many chats are never practised on, they only decide what is kept
CELL=200                                                         # leftovers are counted in 200ths of a step, so -99..99 fits one byte
NAPS,NAP_RATE=6,.006; NIGHTS,HEAL_RATE=4,.001; LAST=4; TOP=512

def leftover(rest,K,m): return ((rest.float().clamp(-m-.49,m+.49)-K)*CELL).round().clamp(-99,99).to(torch.int8)
class Carry:
    """Every digit with its leftover, and how strong pushes usually are: one number for each row and one for each column."""
    def __init__(s,m): s.m=m; s.row={}; s.col={}; s.n=0
    def move(s,key,K,C,push,rate):
        """push: which way each digit should go. Changes K, gives back the new leftovers. Call tick() once before the tables of a step."""
        y=push*push; r,c=y.mean(1,keepdim=True),y.mean(0,keepdim=True); del y
        if key not in s.row: s.row[key],s.col[key]=r*.01,c*.01
        else: s.row[key].lerp_(r,.01); s.col[key].lerp_(c,.01)
        push/=(s.row[key]*s.col[key]/s.row[key].mean()/(1-.99**s.n)).sqrt()+1e-12
        t=push.mul_(-rate*CELL).add_(C); t=torch.floor(t.add_(torch.rand_like(t)))
        go=(t>=CELL//2).to(torch.int8)-(t<=-(CELL//2)).to(torch.int8); go*=((K+go).abs()<=s.m); K+=go; t-=go.float()*CELL       # at the last digit no push piles up
        return t.clamp_(-99,99).to(torch.int8)
    def tick(s): s.n+=1
def slower(i,steps): return .5*(1+math.cos(math.pi*i/steps))+.02

def tables(src,names,D,T_,mode,log,ids=None):
    """Like egypt_shrink.tables, with sleep. Yields every table as whole numbers and scales."""
    levels,_=H.MODES[mode]; m=(levels-1)//2; g=H.width(levels); dev='cuda'; pre=D['pre']; t0=time.time(); torch.manual_seed(0)
    if ids is None:
        was=H.CHATS; H.CHATS=CHATS
        try: ids=H.chats(src)
        finally: H.CHATS=was
    nf=len(ids); test=min(CHECK,nf//BATCH//3*BATCH); nr=nf-test; log(f'Reading {nf} ordinary chats: {nr} to practise on, {test} only to check...')
    B,layers,norm,fill,get=H.open_model(src,names,D,dev); emb=B.embed_tokens.weight; E0=emb.data.cpu().clone()
    def embed(): return torch.cat([B(ids[i:i+BATCH].to(dev),use_cache=False).last_hidden_state for i in range(0,nf,BATCH)])
    T=embed(); k=[];s=[]
    for a in range(0,len(emb),16384): q,x,y=H.few_digits(emb.data[a:a+16384],None,H.WORDS); emb.data[a:a+16384]=q.to(emb.dtype); k.append(x.cpu()); s.append(y.cpu())
    yield pre+'embed_tokens.weight',torch.cat(k).numpy(),torch.cat(s).numpy(),H.WORDS
    del k,s; X=embed(); E1=emb.data.cpu().clone(); seen=[l.seen for l in B.layers]; B.embed_tokens.to('cpu'); del emb
    def fewer(v,n):
        """The masks and places were written down for a whole batch; the healing sleep reads one chat at a time."""
        if isinstance(v,torch.Tensor): return v[:n] if v.ndim>1 and v.shape[0]==BATCH and n<BATCH else v
        if isinstance(v,(tuple,list)): return type(v)(fewer(x,n) for x in v)
        return {a:fewer(x,n) for a,x in v.items()} if isinstance(v,dict) else v
    def call(l,k,x,w=None):
        a,o=seen[k] if len(x)==BATCH else fewer(seen[k],len(x)); y=l(x,*a,**o) if w is None else functional_call(l,w,(x,*a),o); return y[0] if isinstance(y,tuple) else y
    def run(l,k,x): return torch.cat([call(l,k,x[i:i+BATCH]) for i in range(0,nf,BATCH)])
    def off(y,t): t=t.float(); return ((y.float()-t)**2).mean(-1)/(t**2).mean(-1)          # every word-piece counts the same, also next to a few with giant signals
    def wide(s,n): return s.repeat_interleave(g,1)[:,:n]
    def rounded(l,k,x,lin):
        """The ordinary Small or Tiny rounding -> digits, scales and leftovers of every table."""
        K,sc,C={},{},{}
        for G in (('q_proj','k_proj','v_proj'),('o_proj',),('gate_proj','up_proj'),('down_proj',)):
            G=[lin[n] for n in G if n in lin]; n=G[0][1].in_features; A=torch.zeros(n,n,device=dev)
            def note(_,a,out): z=a[0].flatten(0,-2).float(); A.addmm_(z.T,z)
            h=G[0][1].register_forward_hook(note); [call(l,k,x[i:i+BATCH]) for i in range(0,nf,BATCH)]; h.remove(); A/=ids.numel()
            for nm,mod in G:
                q,d,s,rest=H.few_digits(mod.weight.data,A.clone(),levels,rest=True); mod.weight.data=q.to(mod.weight.dtype); nm+='.weight'; K[nm],sc[nm],C[nm]=d,s,leftover(rest,d,m); del q,d,s,rest
            del A
        return K,sc,C
    def nap(l,k,x,t,K,sc,C):
        big={n:wide(sc[n],K[n].shape[1]) for n in K}; rule=Carry(m); steps=NAPS*(nr//BATCH); i=0
        def now(): return {n:(K[n]*big[n]).to(torch.bfloat16) for n in K}
        def check(): w=now(); return sum(off(call(l,k,x[i:i+BATCH],w),t[i:i+BATCH]).sum().item() for i in range(nr,nf,BATCH))
        best=check(); keep=[{n:v.cpu() for n,v in d.items()} for d in (K,C)]
        for e in range(NAPS):
            for b in torch.randperm(nr)[:nr//BATCH*BATCH].view(-1,BATCH):
                w={n:v.requires_grad_() for n,v in now().items()}
                with torch.enable_grad(): off(call(l,k,x[b],w),t[b]).mean().backward()
                i+=1; rule.tick()
                for n in K: d=w[n].grad.float()*big[n]; w[n].grad=None; C[n]=rule.move(n,K[n],C[n],d,NAP_RATE*slower(i,steps)); del d
                del w
            c=check()
            if c<best: best=c; keep=[{n:v.cpu() for n,v in d.items()} for d in (K,C)]
        return [{n:v.to(dev) for n,v in d.items()} for d in keep]
    own='lm_head.weight' in T_ and not S.twice(names,T_); vocab=E0.shape[0]
    size=sum(math.prod(names[f'{pre}layers.{len(layers)-1}.{n}.weight'][1]) for n,x in layers[-1].named_modules() if isinstance(x,nn.Linear)); torch.cuda.empty_cache()
    room=torch.cuda.mem_get_info()[0]; fits=int((room*.97-1.5*E0.numel()*2-vocab*ids.shape[1]*4*5)/(size*8.5)); last=max(0,min(LAST,len(layers),fits)); bricks=[]
    for k,l in enumerate(layers):
        l.eval(); fill(l,f'{pre}layers.{k}.'); l.requires_grad_(False); lin={n.split('.')[-1]:(n,x) for n,x in l.named_modules() if isinstance(x,nn.Linear)}
        Y=run(l,k,T); K,sc,C=rounded(l,k,X,lin); K,C=nap(l,k,X,Y,K,sc,C); T=Y; del Y; P=dict(l.named_parameters())
        if last and k==len(layers)-last: X0=X.cpu()                 # where the healing sleep starts
        for n in K: P[n].data=(K[n]*wide(sc[n],K[n].shape[1])).to(torch.bfloat16)
        X=run(l,k,X)                                             # every next layer practises on what this one really gives
        if k<len(layers)-last:
            l.to('meta')
            for n in K: yield f'{pre}layers.{k}.{n}',K[n].cpu().numpy(),sc[n].cpu().numpy(),levels
        else:
            for n in K: P[n].data=torch.empty(0,device=dev)
            bricks.append([k,l,*({n:v.cpu() for n,v in d.items()} for d in (K,C,sc))])       # wait for the healing sleep, out of the way
        del K,C,sc,P,lin; torch.cuda.empty_cache(); left=(time.time()-t0)/(k+1)*(len(layers)-k-1)+30*NIGHTS
        log(f'  {k+1} of {len(layers)} parts'+(f', about {left/60:.0f} minutes left' if left>90 else ''))
    if last:
        X=X0.to(dev); del X0; big={}
        for b in bricks:
            for j in (2,3,4): b[j]={n:v.to(dev) for n,v in b[j].items()}
            big[b[0]]={n:wide(v.to(torch.bfloat16),b[2][n].shape[1]).clone() for n,v in b[4].items()}
        def now(): return {b[0]:{n:b[2][n]*big[b[0]][n] for n in b[2]} for b in bricks}
        def go(i,w):
            x=X[i:i+1]
            for b in bricks: x=call(b[1],b[0],x,w[b[0]])
            return x
    if own:                                                      # an output table of its own: finer digits, like the word table
        W0=get('lm_head.weight'); w=now() if last else None; A=0
        for i in range(nf): z=norm(go(i,w) if last else X[i:i+1]).flatten(0,-2).float(); A=A+z.T@z/ids.numel()
        out=[H.few_digits(W0[a:a+16384],A.clone(),H.WORDS) for a in range(0,len(W0),16384)]; E0=W0.cpu(); E1=torch.cat([x[0].to(torch.bfloat16) for x in out]).cpu(); head=[torch.cat([x[j].cpu() for x in out]).numpy() for j in (1,2)]; del W0,out,A,w
    if last:
        log(f'The healing sleep: the last {last} layers practise together...'); conf=json.load(open(src+'/config.json',encoding='utf-8')); soft=conf.get('final_logit_softcapping') or (conf.get('text_config') or {}).get('final_logit_softcapping')
        def words(y,W): z=F.linear(norm(y),W).float(); return (soft*torch.tanh(z/soft) if soft else z)[0].log_softmax(-1)
        W=E0.to(dev); tv,ti,tr=[],[],[]
        for i in range(nf): v,x=words(T[i:i+1],W).topk(min(TOP,vocab-1),-1); tv.append(v); ti.append(x); tr.append((1-v.exp().sum(-1)).clamp(min=1e-6))      # the original's likeliest next words, and how much is left for all the others
        del W,T; torch.cuda.empty_cache(); W=E1.to(dev)
        def far(z,i): q=z.gather(-1,ti[i]); left=(1-q.exp().sum(-1)).clamp(min=1e-6); return ((tv[i].exp()*(tv[i]-q)).sum(-1)+tr[i]*(tr[i].log()-left.log())).mean()
        def check(): w=now(); return sum(far(words(go(i,w),W),i).item() for i in range(nr,nf))/test
        first=best=check(); hold=lambda: [[{n:v.cpu() for n,v in b[j].items()} for j in (2,3)] for b in bricks]; keep=hold(); rule=Carry(m); steps=NIGHTS*(nr//2); i=0
        for e in range(NIGHTS):
            for pair in torch.randperm(nr)[:nr//2*2].view(-1,2).tolist():
                w={k:{n:v.requires_grad_() for n,v in t.items()} for k,t in now().items()}
                for j in pair:
                    with torch.enable_grad(): (far(words(go(j,w),W),j)/2).backward()
                i+=1; rule.tick()
                for b in bricks:
                    for n in b[2]: v=w[b[0]][n]; d=v.grad.float()*big[b[0]][n]; v.grad=None; b[3][n]=rule.move((b[0],n),b[2][n],b[3][n],d,HEAL_RATE*slower(i,steps)); del d,v
                del w
            c=check(); log(f'  night {e+1} of {NIGHTS}: distance from the original {c:.3f} (before {first:.3f})'+('' if c<best else ', not better, so not kept'))
            if c<best: best=c; keep=hold()
        for b,(K,_) in zip(bricks,keep):
            for n in K: yield f'{pre}layers.{b[0]}.{n}',K[n].numpy(),b[4][n].cpu().numpy(),levels
    else: log('The card has too little free memory for the healing sleep, so only the nap was done.')
    if own: yield 'lm_head.weight',*head,H.WORDS
