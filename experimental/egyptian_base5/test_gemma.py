# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Compares a converted Gemma with the saved original scores. Usage: test_gemma.py CONVERTED_FOLDER [seconds]"""
import sys,time,json,numpy as np,psutil,egypt_model as E,test_words as W
from transformers import PreTrainedTokenizerFast
F=sys.argv[1]; end=time.time()+float(sys.argv[2] if len(sys.argv)>2 else 60); tok=PreTrainedTokenizerFast(tokenizer_file=F+'/tokenizer.json'); ids=[2]+tok(W.TEXT,add_special_tokens=False).input_ids; R=np.load('_gem32.npy',mmap_mode='r'); assert len(R)==len(ids)
t=time.time(); m=E.Egypt(F,maxlen=128,threads=E.THREADS); print(f'loaded {m.weights/1e9:.2f} billion weights in {time.time()-t:.1f}s, {m.bytes/1e9:.2f} GB, free memory {psutil.virtual_memory().available/1e9:.1f} GB',flush=True)
G=[]; T=[]
for i in ids:
    t=time.time(); G.append((m.step(i)/2**32).astype(np.float32)); T.append(time.time()-t); g=G[-1]; r=R[len(G)-1]
    if len(G)<=4 or len(G)%10==0: print(f'word {len(G)}: {T[-1]:.2f}s, next {tok.decode([int(g.argmax())])!r} original {tok.decode([int(r.argmax())])!r}, score difference {np.linalg.norm(g-r)/np.linalg.norm(r)*100:.2f}%',flush=True)
    if time.time()>end: break
G=np.array(G); R=np.array(R[:len(G)]); ppl=lambda g:float(np.exp(np.mean([np.logaddexp.reduce(g[i].astype(np.float64))-g[i,ids[i+1]] for i in range(min(len(g),len(ids)-1))])))
print(f'{len(G)} of {len(ids)} words: same next word {np.mean(G.argmax(-1)==R.argmax(-1))*100:.1f}%, score difference {np.linalg.norm(G-R)/np.linalg.norm(R)*100:.2f}%, perplexity {ppl(G):.3f} (original {ppl(R):.3f}); middle speed {np.median(T):.2f}s a word')
