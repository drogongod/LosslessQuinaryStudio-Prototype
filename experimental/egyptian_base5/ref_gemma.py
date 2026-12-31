# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""The original Gemma 4 text model, run by the standard library one layer at a time so it needs little memory.
Usage: ref_gemma.py FOLDER OUT_PREFIX 16|32 [words]. Saves scores for the test text and greedy answers to the test questions."""
import sys,json,time,numpy as np,torch
from safetensors import safe_open
from transformers.models.gemma4 import modeling_gemma4 as G
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers import PreTrainedTokenizerFast
import test_words as W
F,out,bits=sys.argv[1:4]; words=int(sys.argv[4]) if len(sys.argv)>4 else 12; dt=torch.float32 if bits=='32' else torch.bfloat16; dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_grad_enabled(False)
t=json.load(open(F+'/config.json'))['text_config']; t['model_type']='gemma4_text'; c=Gemma4TextConfig(**t); c._attn_implementation='eager'; h=safe_open(F+'/model.safetensors','pt'); pre='model.language_model.'
tok=PreTrainedTokenizerFast(tokenizer_file=F+'/tokenizer.json'); ids=lambda s:[2]+tok(s,add_special_tokens=False).input_ids
emb=h.get_tensor(pre+'embed_tokens.weight'); rope=G.Gemma4TextRotaryEmbedding(c).to(dev); layer=[None]*c.num_hidden_layers
def load(i):
    with torch.device('meta'): l=G.Gemma4TextDecoderLayer(c,i)
    sd={k[len(f'{pre}layers.{i}.'):]:h.get_tensor(k).to(dev,dt) for k in h.keys() if k.startswith(f'{pre}layers.{i}.')}; r=l.load_state_dict(sd,strict=True,assign=True); return l.eval()
norm=h.get_tensor(pre+'norm.weight').to(dev,dt)
def run(batch):                                             # list of word lists -> last hidden state of each
    xs=[(emb[torch.tensor(b)].to(dev,dt)*torch.tensor(c.hidden_size**.5,dtype=dt))[None] for b in batch]
    for i in range(c.num_hidden_layers):
        l=load(i); k=c.layer_types[i]
        for j,x in enumerate(xs):
            n=x.shape[1]; pos=rope(x,torch.arange(n,device=dev)[None],k); mask=torch.full((n,n),torch.finfo(dt).min,device=dev,dtype=dt).triu(1)[None,None]; assert n<c.sliding_window
            r=l(x,None,shared_kv_states={},position_embeddings=pos,attention_mask=mask); xs[j]=r[0] if isinstance(r,tuple) else r
        del l
    return [(x[0].float()*(x[0].float().pow(2).mean(-1,keepdim=True)+c.rms_norm_eps).pow(-.5)*norm.float()).to(dt) for x in xs]
def score(x):
    o=[]
    for a in range(0,emb.shape[0],32768): o.append((x@emb[a:a+32768].to(dev,dt).T).float().cpu())
    s=torch.cat(o,-1); return torch.tanh(s/c.final_logit_softcapping)*c.final_logit_softcapping
b=[ids(W.TEXT)]+[ids(q) for q in W.ASK]; s=time.time(); x=run(b); np.save(f'{out}{bits}.npy',score(x[0]).numpy()); print(bits,'bits: text read in',round(time.time()-s),'s on',dev,flush=True)
say=[[] for _ in W.ASK]
for n in range(words):
    if n: x=[None]+run(b[1:])
    for j in range(len(W.ASK)): w=int(score(x[j+1][-1:])[0].argmax()); say[j].append(w); b[j+1].append(w)
json.dump(say,open(f'{out}{bits}.json','w')); [print(repr(q),'->',repr(tok.decode(a))) for q,a in zip(W.ASK,say)]
