# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Qwen3-1.7B with every weight matrix run by the exact Egyptian base-5 code, against the original.
Usage: talk.py original | talk.py egypt 8|15 [spill]     (8 or 15 = bits kept for the numbers flowing in)
Egyptian: all weight x input math. Still ordinary: attention's value x value math, norms, curves, position math."""
import sys,time,json,math,os,ctypes as C,numpy as np
mode=sys.argv[1]; bits=int(sys.argv[2]) if mode=='egypt' else 0; spill=sys.argv[-1]=='spill'; sys.argv=['x','','spill' if spill else '']
import torch,test_egypt5 as t
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(8); torch.set_grad_enabled(False); TH=8
tok=AutoTokenizer.from_pretrained(t.MODEL); m=AutoModelForCausalLM.from_pretrained(t.MODEL,dtype=torch.bfloat16).eval()
class Egypt(torch.nn.Module):
    calls=0
    def __init__(s,w):
        super().__init__(); s.P=t.Packed(w.view(torch.int16).numpy().view(np.uint16)); s.e=(s.P.rb.astype(np.int32)-134)
        s.z=np.zeros(s.P.K,np.int8); s.y=np.zeros(2*s.P.M,np.int64)
    def one(s,q):
        s.z[:s.P.k]=q; assert s.P.run(s.z,s.y,TH)==0; Egypt.calls+=1
        lo=s.y[0::2]      # signed halves: adding a huge unsigned half to a negative one would round
        return (s.y[1::2]+(lo<0)).astype(np.float64)*2.0**64+lo.astype(np.float64)
    def forward(s,x):
        X=x.float().numpy().reshape(-1,s.P.k); out=np.empty((len(X),s.P.M),np.float32); top=2**(bits-1)-1 if bits==8 else 16255
        for i,v in enumerate(X):
            k=math.floor(math.log2(top/max(float(np.abs(v).max()),1e-30)))      # scale is a pure doubling count
            q=np.rint(np.ldexp(v,k)).astype(np.int32)
            if bits==8: y=s.one(q)
            else: hi=(q+64)>>7; y=np.ldexp(s.one(hi),7)+s.one(q-(hi<<7))          # two passes, second one doubled 7 times
            out[i]=np.ldexp(y,s.e-k)
        return torch.from_numpy(out).reshape(*x.shape[:-1],s.P.M).to(x.dtype)
if mode=='egypt':
    size=0; a=time.time()
    for n,mod in list(m.named_modules()):
        for c,l in list(mod.named_children()):
            if isinstance(l,torch.nn.Linear):
                assert l.bias is None; E=Egypt(l.weight.data); size+=E.P.bytes; setattr(mod,c,E)
    left=[n for n,x in m.named_modules() if isinstance(x,torch.nn.Linear)]; print(f'packed in {time.time()-a:.0f}s, {size/1e9:.2f} GB, ordinary weight layers left: {len(left)}',flush=True)
R={}; a=time.time()
text="The river was low that summer, so the boys walked across the stones to the old mill. Water is made of hydrogen and oxygen, and it freezes at zero degrees Celsius. In 1969 two astronauts walked on the Moon while a third stayed in orbit above them."
ids=tok(text,return_tensors='pt').input_ids; lg=m(ids).logits[0].float(); R['ppl']=float(torch.exp(torch.nn.functional.cross_entropy(lg[:-1],ids[0,1:]))); R['pick']=lg.argmax(-1).tolist()
np.save(f'{t.HERE}/_logits_{mode}{bits or ""}.npy',lg[:,:].numpy().astype(np.float16)); print('perplexity %.4f over %d words-pieces, %.0fs'%(R['ppl'],ids.shape[1]-1,time.time()-a),flush=True)
R['say']={}
for q in ('The capital of France is','Two plus three equals','The opposite of hot is'):
    i=tok(q,return_tensors='pt').input_ids; b=time.time(); o=m.generate(i,max_new_tokens=16,do_sample=False)[0,i.shape[1]:]; R['say'][q]=tok.decode(o); print(repr(q),'->',repr(R['say'][q]),f'{len(o)/(time.time()-b):.2f} tok/s',flush=True)
json.dump(R,open(f'{t.HERE}/talk_{mode}{bits or ""}{"_spill" if spill else ""}.json','w'),indent=1)
if mode=='egypt':
    print('Egyptian layer runs:',Egypt.calls); O=json.load(open(t.HERE+'/talk_original.json')); L=np.load(t.HERE+'/_logits_original.npy').astype(np.float32); D=lg.numpy()-L
    print(f"original perplexity {O['ppl']:.4f}; same next pick {np.mean(np.array(O['pick'])==np.array(R['pick']))*100:.1f}%; score difference {np.linalg.norm(D)/np.linalg.norm(L):.4f}; identical sentences {sum(O['say'][k]==R['say'][k] for k in O['say'])} of 3")
