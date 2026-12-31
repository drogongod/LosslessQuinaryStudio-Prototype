# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Checks the graphics card engine against the processor engine: every total must be the same whole number.
test_card.py            made-up tables, awkward cases, a card that fails, and a look for multiplies in the card's code
test_card.py FOLDER [N] a converted model: N words, every score compared"""
import _here
import sys,os,re,time,subprocess,ctypes as C,numpy as np,egypt_model as E
L=E.L;P=E.P;p=E.p;r=np.random.default_rng(5);bad=[]
def check(n,ok,i=''): print(('PASS ' if ok else 'FAIL ')+n,i,flush=True); bad.extend([] if ok else [n])
def tables():
    c=E.Card(9000,4096,2**28); check('card opens',c.on,c.why)
    if not c.on: return
    g=lambda M,k,s: (r.normal(0,s,(M,k)).astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
    near=np.array([u for u in range(65536) if 100<=(u>>7)&255<=140],np.uint16)
    T=[('every number from 2^-27 to 2^13',np.resize(near,(82,128))),('ordinary weights',g(2048,2048,.02)),('odd shape',g(37,300,.05)),('three chunks',g(33,2300,.02)),('widest input',g(700,4096,.02)),('wild sizes',r.choice(near,(64,256)))]
    z=g(32,1152,.01); z[r.random(z.shape)<.3]=0; z[:,200:400]=0; z[5]=0; T.append(('many zeros, negative zeros',np.where(r.random(z.shape)<.1,0x8000,z).astype(np.uint16)))
    b=g(32,1024,.02); b[:]=0x3fff; b[1]|=0x8000; T.append(('largest totals',b)); T.append(('nothing but zeros',np.zeros((32,128),np.uint16)))
    v=g(64,512,.02); v[3,7]=0x4100; v[3,9]=0x2480; v[40]=g(1,512,3e-7)[0]; T.append(('one giant, one speck, one faint row',v))
    for n,u in T:
        M,k=u.shape; a=E.pack(u); t=E.table(a,M,k); f=E.table(a,M,k); K=t.K; ok=c.load(f,sum(x.nbytes for x in a.values()))==1; diff=0
        for q in (r.integers(-16255,16256,K),np.full(K,16255),np.full(K,-16255),np.where(r.random(K)<.5,-1,0)):
            q=q.astype(np.int16); q[k:]=0; y=np.empty(M,np.int64); w=np.empty(M,np.int64); L.egypt5t_run(C.byref(t),P(p(q)),-14,P(p(y)),4); L.egypt5t_run(C.byref(f),P(p(q)),-14,P(p(w)),4); diff+=int((y!=w).sum())
        check(n,ok and not diff and L.egypt5t_card_on(),f'{M}x{k}, {diff} different {c.L.card_error().decode()}')
    u=g(4096,2048,.02); a=E.pack(u); t=E.table(a,4096,2048); f=E.table(a,4096,2048); size=sum(x.nbytes for x in a.values()); real=c.L.card_free; c.L.card_free=lambda: size//2; part=c.load(f,size); c.L.card_free=real
    q=r.integers(-16255,16256,2048).astype(np.int16); y=np.empty(4096,np.int64); w=np.empty(4096,np.int64); L.egypt5t_run(C.byref(t),P(p(q)),-14,P(p(y)),4); L.egypt5t_run(C.byref(f),P(p(q)),-14,P(p(w)),4)
    check('one table shared between card and processor',.1<part<1 and (y==w).all() and L.egypt5t_card_on(),f'{part*100:.0f}% on the card, {int((y!=w).sum())} different')
    dead=C.CFUNCTYPE(P)(lambda:None); L.egypt5t_card(C.cast(c.L.card_begin,P),C.cast(dead,P)); L.egypt5t_run(C.byref(f),P(p(q)),-14,P(p(w)),4)
    check('if the card fails, the processor takes over with the same answer',(y==w).all() and not L.egypt5t_card_on()); c.close()
def code():
    f=E.HERE+'/egypt_card'+E.EXT; see=lambda k: subprocess.run(['cuobjdump',k,f],capture_output=True,text=True).stdout
    two=lambda x: (x=='RZ' or re.fullmatch(r'-?(0x[0-9a-f]+|\d+)',x)) and (x=='RZ' or (lambda n:n&(n-1)==0)(abs(int(x,0))))      # nothing, or a doubling by another name
    ops=re.findall(r'^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\s+([^;{}]*);',see('-ptx'),re.M); odd=[]; same=0
    for o,a in ops:
        if not re.match(r'(mul|mad|div|rem|sqrt|rcp|fma|sad)',o) and not re.search(r'\.f(16|32|64)',o): continue
        a=[x.strip() for x in a.split(',')]
        if o[0]=='m' and two(a[2]): same+=1
        else: odd.append(o+' '+','.join(a))
    check('no multiply, divide or decimals in the card program',len(ops)>200 and not odd,f'{len(ops)} instructions, {same} doublings; '+'; '.join(odd[:8]))
    chip=re.findall(r'/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][\w.]*)\s*([^;]*);',see('-sass')); odd=[]; same=0; held={}
    for o,a in chip:
        a=a.replace('.reuse',''); k=[x.strip() for x in a.split(',')]
        if re.fullmatch(r'U?R\d+',k[0]):                       # remember registers that hold a plain number
            if (o.startswith(('MOV','UMOV')) or o=='IMAD.MOV.U32') and re.fullmatch(r'0x[0-9a-f]+',k[-1]): held[k[0]]=k[-1]; continue
            now=held.pop(k[0],None)
            if now and k[0] in k[1:]: a=','.join([k[0]]+[now if x==k[0] else x for x in k[1:]])
        a=','.join([k[0]]+[held.get(x,x) for x in [y.strip() for y in a.split(',')][1:]])
        if not re.match(r'U?(IMAD|IMUL|XMAD|F|D|MUFU|HADD|HMUL|I2F|VIMAD)',o) or o.startswith(('FLO','UFLO')): continue
        a=[x.strip() for x in a.split(',')]; b=[x for x in a if not re.fullmatch(r'U?P\w+',x)]
        if 'IMAD' in o and any(two(x.replace('URZ','RZ')) for x in b[1:3]): same+=1            # the chip's adder is reached through the instruction called IMAD
        else: odd.append(o+' '+','.join(a))
    check('nor in what the chip really runs',len(chip)>200 and not odd,f'{len(chip)} instructions, {same} moves, adds and doublings under the name IMAD; '+'; '.join(odd[:8]))
def model(F,N):
    from test_words import TEXT; from transformers import AutoTokenizer
    ids=(AutoTokenizer.from_pretrained(F)(TEXT).input_ids*9)[:N]; out=[]; said=[]
    for card in (True,False):
        t=time.time(); m=E.Egypt(F,maxlen=N+1,threads=int(os.environ.get('T',E.THREADS)),card=card); a=time.time()-t; m.step(ids[0]); m.reset(); t=time.time(); o=[m.step(i).copy() for i in ids]; t=time.time()-t
        print(f"{'graphics card' if card else 'processor'}: loaded in {a:.1f}s, {N/t:.2f} word-pieces/s"+(f', {m.on_card/1e9:.2f} of {m.bytes/1e9:.2f} GB on the card {m.card.why}, still on: {L.egypt5t_card_on()}' if card else ''),flush=True)
        if card: check('the card really did the work',bool(m.on_card) and L.egypt5t_card_on()==1)
        if m.whole: print('    every layer runs on the card, nothing in between waits for the processor')
        m.reset(); w=ids[0]; talk=[]
        for i in range(N): w=L.egypt_next(C.byref(m.m),w,P(p(m.out))); talk.append(w)
        said.append(talk)
        m.close(); out.append(np.array(o)); del m
    check('and they write the same words by themselves',said[0]==said[1] and min(said[0])>=0,f'{N} words')
    check('every score is the same whole number',(out[0]==out[1]).all(),f'{int((out[0]!=out[1]).sum()):,} of {out[0].size:,} different')
if len(sys.argv)>1: model(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 40)
else: tables(); code()
print('RESULT',bad or 'ok'); sys.exit(bool(bad))
