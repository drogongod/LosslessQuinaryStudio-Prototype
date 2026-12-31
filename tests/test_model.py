# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Checks for egypt_model.c. Usage: python test_model.py math | original | model   (set EGYPT_MODEL for the last two)"""
import _here
import sys,os,math,json,time,re,shutil,subprocess,ctypes as C,numpy as np
from fractions import Fraction
import egypt_model as E
L=E.L; bad=[]
def check(n,ok,info=''): print(('PASS ' if ok else 'FAIL ')+n,info,flush=True); bad.extend([] if ok else [n])
from test_words import TEXT,ASK
if sys.argv[1]=='math':
    from decimal import Decimal,getcontext; getcontext().prec=40; r=np.random.default_rng(1); u=C.c_uint64; hl=lambda v:(u(v>>64),u(v&(2**64-1)))
    L.eg_mul.restype=L.eg_dot.restype=L.eg_pow.restype=L.eg_log2.restype=C.c_int64; L.eg_div.restype=L.eg_root.restype=u
    A=[int(v) for v in r.integers(-2**31,2**31,4000)]; B=[int(v) for v in r.integers(-2**31,2**31,4000)]
    check('product by doubling, 4,000 pairs',all(L.eg_mul(C.c_int64(a),C.c_int64(b))==a*b for a,b in zip(A,B)))
    a=np.array([v>>7 for v in A],np.int64); wrong=0
    for st in (5,9,10,12,13):
        lim=2**(2*st-1); b=r.integers(-lim,lim,4000); b[:4]=[-lim,lim-1,0,-1]; o=np.empty(4000,np.int64); L.eg_vmul(E.P(E.p(a)),E.P(E.p(b)),E.P(E.p(o)),4000,st); wrong+=int((o!=a*b).sum())
    check('many products at once, 20,000 pairs with the extreme values',wrong==0,f'wrong {wrong}')
    q=r.integers(-16255,16256,(500,128)).astype(np.int16); k=r.integers(-16255,16256,(500,128)).astype(np.int16); q[0]=k[0]=16255; k[1]=-16255; q[1]=16255
    check('attention matching, 500 rows of 128',all(L.eg_dot(E.P(E.p(x)),E.P(E.p(y)),128)==int((x.astype(np.int64)*y).sum()) for x,y in zip(q,k)))
    y=r.integers(-16383,16384,(500,512)).astype(np.int16); z=r.integers(-32768,32768,(500,512)).astype(np.int16); y[0]=-16383; z[0]=-32768
    check('attention matching, 500 rows of 512 with extreme values',all(L.eg_dot(E.P(E.p(a)),E.P(E.p(b)),512)==int((a.astype(np.int64)*b).sum()) for a,b in zip(z,y)))
    N=[int(x)*2**int(s)+int(y) for x,y,s in zip(r.integers(1,2**62,2000),r.integers(0,2**62,2000),r.integers(0,60,2000))]; D=[int(x)>>int(s) for x,s in zip(r.integers(2**61,2**62,2000),r.integers(0,58,2000))]
    ok=[(n,d) for n,d in zip(N,D) if n//d<2**64]; check('long division',all(L.eg_div(*hl(n),u(d))==n//d for n,d in ok),f'{len(ok)} cases')
    check('square root',all(L.eg_root(*hl(n))==math.isqrt(n) for n in N+[0,1,2,3,4,2**126]))
    X=[int(v) for v in r.integers(0,30*2**57,1500)]+[0,1,2**60-1,2**60]; X=[8*x for x in X[:1500]]+X[1500:]
    e=max(abs(Fraction(L.eg_pow(*hl(x),56),2**56)-Fraction(Decimal(2)**(-Decimal(x)/2**60))) for x in X); check('powers of two',e<2**-38,f'largest error {float(e):.1e}')
    e=max(abs(L.eg_log2(C.c_uint32(v))/2**56-math.log2(v)) for v in [2,3,96,128,10000,1000000,999983]); check('logarithm',e<1e-11,f'largest error {e:.1e}')
    e=0; c=C.c_int64(); s=C.c_int64()
    for t in [int(v) for v in r.integers(0,2**63,3000)]+[0,2**61,2**62,2**63]:
        L.eg_turn(u(t),C.byref(c),C.byref(s)); w=2*math.pi*(t/2**64); e=max(e,abs(c.value/2**60-math.cos(w)),abs(s.value/2**60-math.sin(w)))
    check('cosine and sine',e<1e-11,f'largest error {e:.1e}')
    od=shutil.which('objdump')
    if not od: check('objdump on PATH',False)
    else:
        f='';hit={};seen=set()
        for l in subprocess.run([od,'-d','--no-show-raw-insn',E.HERE+'/egypt_engine'+E.EXT],capture_output=True,text=True).stdout.splitlines():
            m=re.match(r'[0-9a-f]+ <(.*)>:',l)
            if m: f=m[1]; continue
            x=re.match(r'\s*[0-9a-f]+:\s+(\S+)',l)
            if x and re.match(r'(eg_|egypt|ask|answer|row_to|run|chunk|prepare|do_|lead|share|take_job|together|attend|norm|rope|root|fit|two_to|div128|addmul|tofix|ordinary)',f):
                seen.add(f)
                if re.match(r'(imul|mul|idiv|div|v?p?mul|vpmadd|v?div|vfn?m|v?sqrt|v?rcp|v?rsqrt)',x[1]): hit.setdefault(f,set()).add(x[1])
        allowed={k for k in hit if k.startswith(('ordinary_row','egypt5t_pack','egypt5t_unpack','egypt5t_lay'))}     # storage and loading only, not called while running
        check('no multiply or divide anywhere in the running program',not set(hit)-allowed,f'{ {k:v for k,v in hit.items() if k not in allowed} or ""} {len(seen)} routines checked; outside the running math: {sorted(allowed)}'); check('detector works','ordinary_row' in hit); check('the weight loop itself was looked at',all(any(f.startswith(n) for f in seen) for n in ('chunk','prepare')))
else:
    from transformers import AutoTokenizer
    F=os.environ['EGYPT_MODEL']; tok=AutoTokenizer.from_pretrained(F); ids=tok(TEXT).input_ids
    if sys.argv[1]=='original':
        import torch; from transformers import AutoModelForCausalLM; torch.set_num_threads(8); torch.set_grad_enabled(False)
        for name,dt in (('16',torch.bfloat16),('32',torch.float32)):
            m=AutoModelForCausalLM.from_pretrained(F,dtype=dt).eval(); t=time.time(); lg=m(torch.tensor([ids])).logits[0].float().numpy(); np.save(f'_ref{name}.npy',lg); say={}; n=0; t=time.time()
            for q in ASK: i=tok(q,return_tensors='pt').input_ids; o=m.generate(i,max_new_tokens=16,do_sample=False)[0,i.shape[1]:].tolist(); say[q]=o; n+=len(o)
            json.dump(say,open(f'_say{name}.json','w')); print(f'original at {name} bits: {n/(time.time()-t):.2f} words-pieces/s'); del m
    else:
        ppl=lambda g:float(np.exp(np.mean([np.logaddexp.reduce(g[i].astype(np.float64))-g[i,ids[i+1]] for i in range(len(ids)-1)])))
        t=time.time(); m=E.Egypt(F,threads=E.THREADS); print(f'loaded {m.weights/1e9:.2f} billion weights in {time.time()-t:.0f}s, {m.bytes/1e9:.2f} GB',flush=True)
        t=time.time(); g=np.array([m.step(i)/2**32 for i in ids],np.float32); d=time.time()-t; print(f'read {len(ids)} word-pieces, {len(ids)/d:.2f}/s; perplexity {ppl(g):.3f}',flush=True)
        G={k:np.load(f'_ref{k}.npy') for k in ('16','32')}; G['Egyptian']=g
        for k in ('16','Egyptian'): print(f'{k:>8} against the 32-bit original: same next word {np.mean(G[k].argmax(-1)==G["32"].argmax(-1))*100:.1f}%, score difference {np.linalg.norm(G[k]-G["32"])/np.linalg.norm(G["32"]):.5f}, perplexity {ppl(G[k]):.3f} (32-bit {ppl(G["32"]):.3f})',flush=True)
        S={k:json.load(open(f'_say{k}.json')) for k in ('16','32')}; n=0; t=time.time(); mine={}
        for q in ASK: mine[q]=list(m.say(tok(q).input_ids,16)); n+=len(mine[q]); print(repr(q),'->',repr(tok.decode(mine[q])),{k+'-bit same':mine[q]==S[k][q] for k in S},flush=True)
        print(f'{n/(time.time()-t):.2f} word-pieces/s including reading the questions')
print('RESULT',bad or 'ok'); __import__('sys').exit(bool(bad))
