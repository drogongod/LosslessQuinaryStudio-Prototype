# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Converted model against the original, on a long text. Needs PyTorch and enough memory for the original.
Usage: test_compare.py ORIGINAL_FOLDER CONVERTED_FOLDER [N word-pieces, default 2000] [--cpu]
The original is run by the standard Transformers library, at its own 16 bits and widened to 32 bits (the reference)."""
import _here
import sys,time,json,numpy as np,torch,egypt_model as E
from transformers import AutoModelForCausalLM,AutoTokenizer
a=[x for x in sys.argv[1:] if not x.startswith('--')]; F,G=a[:2]; N=int(a[2]) if len(a)>2 else 2000; dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_grad_enabled(False)
ids=AutoTokenizer.from_pretrained(F)(open(_here.ROOT+'/tests/long_text.txt',encoding='utf-8').read()).input_ids[:N]; N=len(ids)
def original(kind): m=AutoModelForCausalLM.from_pretrained(F,dtype=kind).to(dev).eval(); r=m(torch.tensor([ids],device=dev)).logits[0].float().cpu().numpy(); del m; torch.cuda.empty_cache(); return r
R=original(torch.float32); H=original(torch.bfloat16)
m=E.Egypt(G,maxlen=N+1,threads=E.THREADS,card='--cpu' not in sys.argv); m.step(ids[0]); m.reset(); t=time.time(); S=np.array([(m.step(i)/2**32).astype(np.float32) for i in ids]); t=time.time()-t; print(m.where(),f'{N/t:.1f} word-pieces/s over {N}'); m.close()
def ppl(g): l=[float(np.logaddexp.reduce(g[i].astype(np.float64))-g[i,ids[i+1]]) for i in range(N-1)]; return float(np.exp(np.mean(l)))
def row(name,g):
    top=g.argmax(-1); want=R.argmax(-1); best=np.sort(R,-1); gap=(best[:,-1]-best[:,-2])[top!=want]
    print(f'{name:<34} same next word {np.mean(top==want)*100:6.2f}%   score difference {np.linalg.norm(g-R)/np.linalg.norm(R)*100:.3f}%   perplexity {ppl(g):.4f}   widest lead it lost {gap.max() if len(gap) else 0:.3f}',flush=True); return np.linalg.norm(g-R)
row('original widened to 32 bits',R); h=row('original at its own 16 bits',H); s=row('losslessly compressed (this engine)',S)
ok=s<h; print('PASS' if ok else 'FAIL','closer to the 32-bit original than the 16-bit original is'); sys.exit(not ok)
