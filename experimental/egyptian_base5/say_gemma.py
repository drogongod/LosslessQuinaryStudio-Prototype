# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Greedy answers from the converted model, saved so the original can be asked whether it would have picked the same words."""
import sys,json,time,egypt_model as E,test_words as W
from transformers import PreTrainedTokenizerFast
F=sys.argv[1]; n=int(sys.argv[2]); tok=PreTrainedTokenizerFast(tokenizer_file=F+'/tokenizer.json'); m=E.Egypt(F,maxlen=128,threads=E.THREADS); out=[]; t=time.time(); k=0
for q in W.ASK: a=[2]+tok(q,add_special_tokens=False).input_ids; s=list(m.say(a,n,stop=(1,))); out.append([a,s]); k+=len(a)+len(s); print(repr(q),'->',repr(tok.decode(s)),flush=True)
print(f'{k/(time.time()-t):.2f} word-pieces a second'); json.dump(out,open('_gem_say.json','w'))
