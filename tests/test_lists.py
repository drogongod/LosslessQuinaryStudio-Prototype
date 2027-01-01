# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Can the model write an exact list? "Write all the primes to 5,000" and five others, timed, and marked by plain Python. Lists are impossible to bluff.
test_lists.py FOLDER [card|cpu]      a converted model. Close other programs first, or the times mean nothing.
test_lists.py check                  tests the marker itself"""
import _here
import sys,re,time
def primes(a,b):
    s=bytearray([1])*(b+1); s[:2]=b'\0\0'
    for i in range(2,int(b**.5)+1):
        if s[i]: s[i*i::i]=bytes(len(s[i*i::i]))
    return [i for i in range(a,b+1) if s[i]]
TESTS=[('primes to 100','Write all the prime numbers up to 100.',primes(2,100)),
 ('primes to 1,000','Write all the prime numbers up to 1000.',primes(2,1000)),
 ('primes to 5,000','Write all the prime numbers up to 5000.',primes(2,5000)),
 ('primes 7,000 to 7,300','Write all the prime numbers between 7000 and 7300.',primes(7000,7300)),     # a list hardly anybody writes down: harder to know by heart
 ('squares to 2,500','Write all the square numbers from 1 to 2500.',[i*i for i in range(1,51)]),
 ('counting by 7 to 700','Count by sevens from 7 to 700.',list(range(7,701,7)))]
TAIL=' Only the numbers, separated by commas. No other words.'
def mark(text,want):
    """-> right, missing, wrong, said twice, in order, how far it got before the first slip"""
    plain=[int(x) for x in re.findall(r'\d+',text)]; grouped=[int(x.replace(',','')) for x in re.findall(r'\d{1,3}(?:,\d{3})+(?!\d)|\d+',text)]      # "1,009" may be one number or two: take the reading that fits the list
    W=set(want); got=max(plain,grouped,key=lambda g:len(W&set(g))); right=W&set(got); wrong=[x for x in dict.fromkeys(got) if x not in W]; slip=next((i for i,(x,y) in enumerate(zip(got,want)) if x!=y),min(len(got),len(want)))
    return dict(right=len(right),missing=len(W-right),wrong=len(wrong),twice=len(got)-len(set(got)),perfect=got==want,clean=slip,last=max(right,default=0))
def check():
    P=primes(2,5000); j=lambda x:', '.join(map(str,x)); assert len(P)==669 and P[-1]==4999 and len(primes(2,100))==25 and len(primes(2,1000))==168
    a=mark(j(P),P); assert a['perfect'] and a['missing']==a['wrong']==a['twice']==0
    a=mark(j(P[:300]),P); assert not a['perfect'] and a['missing']==369 and a['clean']==300                                     # stopped early
    a=mark(j(P[:10]+[33]+P[10:]),P); assert a['wrong']==1 and a['missing']==0 and a['clean']==10 and not a['perfect']              # one that is not a prime
    a=mark(j(P+P[-5:]),P); assert a['twice']==5 and not a['perfect']                                                              # went round in a circle
    a=mark('2,3,5,7,11',primes(2,11)); assert a['perfect'],a                                                                     # no spaces
    a=mark('997, 1,009, 1,013',[997,1009,1013]); assert a['perfect'],a                                                           # thousands written with a comma
    a=mark('997,1009,1013',[997,1009,1013]); assert a['perfect'],a
    a=mark('101,103,107',[101,103,107]); assert a['perfect'],a                                                                   # three-digit numbers without spaces
    print('the marker is right on all its own tests')
def main():
    import egypt_model as E,json,os; from transformers import AutoTokenizer
    F=sys.argv[1]; tok=AutoTokenizer.from_pretrained(F); m=E.Egypt(F,maxlen=6000,card=(sys.argv[2:] or ['card'])[0]=='card'); print(f'{os.path.basename(F)}: {m.bytes/1e9:.2f} GB, {m.where()}',flush=True)
    load=lambda f: json.load(open(F+'/'+f,encoding='utf-8')); more=load('generation_config.json').get('eos_token_id') or []; stop={*([more] if isinstance(more,int) else more),tok.eos_token_id}
    quiet=[v for k,v in load('config.json').items() if isinstance(v,int) and k.split('_')[0] in ('image','audio','video','boi','eoi','boa','eoa')]
    for name,q,want in TESTS:
        ids=tok(tok.apply_chat_template([dict(role='user',content=q+TAIL)],add_generation_prompt=True,enable_thinking=False,tokenize=False),add_special_tokens=False).input_ids; m.reset(); t=time.time()
        for i in ids[:-1]: m.step(i,False)
        w=ids[-1]; out=[]; first=None
        while len(out)<5500:
            w=m.next(w,quiet); first=first or time.time()-t
            if w in stop: break
            out.append(w)
        s=time.time()-t; r=mark(tok.decode(out),want)
        print(f"{name:22s} {r['right']:3d} of {len(want)} right, {r['wrong']} wrong, {r['twice']} said twice, {'PERFECT' if r['perfect'] else 'clean for the first '+str(r['clean'])+', reached '+str(r['last'])} | {s:.1f} s, first word after {first:.2f} s, {len(out)/s:.0f} pieces a second, {r['right']/s:.1f} right numbers a second{'' if w in stop else '  (cut off)'}",flush=True)
if __name__=='__main__': check() if sys.argv[1]=='check' else main()
