# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""The original Gemma 4 text model, run by the standard library one layer at a time so it needs little memory.
Usage: check_gemma.py FOLDER. Needs _gem32.npy (ref_gemma.py) and _gem_say.json (say_gemma.py)."""
import sys,json,time,numpy as np,torch
from safetensors import safe_open
from transformers.models.gemma4 import modeling_gemma4 as G
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers import PreTrainedTokenizerFast
import test_words as W
F=sys.argv[1]; dt=torch.float32; dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_grad_enabled(False)
t=json.load(open(F+'/config.json'))['text_config']; t['model_type']='gemma4_text'; c=Gemma4TextConfig(**t); c._attn_implementation='eager'; h=safe_open(F+'/model.safetensors','pt'); pre='model.language_model.'
tok=PreTrainedTokenizerFast(tokenizer_file=F+'/tokenizer.json'); ids=lambda s:[2]+tok(s,add_special_tokens=False).input_ids
emb=h.get_tensor(pre+'embed_tokens.weight'); rope=G.Gemma4TextRotaryEmbedding(c).to(dev); layer=[None]*c.num_hidden_layers
def load(i):
    with torch.device('meta'): l=G.Gemma4TextDecoderLayer(c,i)
    sd={k[len(f'{pre}layers.{i}.'):]:h.get_tensor(k).to(dev,dt) for k in h.keys() if k.startswith(f'{pre}layers.{i}.')}; r=l.load_state_dict(sd,strict=True,assign=True); return l.eval()
norm=h.get_tensor(pre+'norm.weight').to(dev,dt)
def run(batch):                                             # [(words, type)] -> last hidden state of each; every layer is read once
    xs=[(emb[torch.tensor(b)].to(dev,d)*torch.tensor(c.hidden_size**.5,dtype=d))[None] for b,d in batch]
    for i in range(c.num_hidden_layers):
        l=load(i); k=c.layer_types[i]
        for want in (torch.float32,torch.bfloat16):          # BF16 weights widened to 32 bits and back are unchanged
            l=l.to(want)
            for j,(b,d) in enumerate(batch):
                if d!=want: continue
                x=xs[j]; n=x.shape[1]; pos=rope(x,torch.arange(n,device=dev)[None],k); mask=torch.full((n,n),torch.finfo(d).min,device=dev,dtype=d).triu(1)[None,None]; assert n<c.sliding_window
                r=l(x,None,shared_kv_states={},position_embeddings=pos,attention_mask=mask); xs[j]=r[0] if isinstance(r,tuple) else r
        del l
    return [(x[0].float()*(x[0].float().pow(2).mean(-1,keepdim=True)+c.rms_norm_eps).pow(-.5)*norm.float()).to(d) for x,(b,d) in zip(xs,batch)]
def score(x):
    o=[(x@emb[a:a+32768].to(dev,x.dtype).T).float().cpu() for a in range(0,emb.shape[0],32768)]
    s=torch.cat(o,-1); return torch.tanh(s/c.final_logit_softcapping)*c.final_logit_softcapping
say=json.load(open('_gem_say.json')); t=time.time(); x=run([(ids(W.TEXT),torch.bfloat16)]+[(a+s,torch.float32) for a,s in say])
g=score(x[0]).numpy(); R=np.load('_gem32.npy'); w=ids(W.TEXT); ppl=lambda g:float(np.exp(np.mean([np.logaddexp.reduce(g[i].astype(np.float64))-g[i,w[i+1]] for i in range(len(w)-1)])))
print(f'original at 16 bits against 32: same next word {np.mean(g.argmax(-1)==R.argmax(-1))*100:.1f}%, score difference {np.linalg.norm(g-R)/np.linalg.norm(R)*100:.2f}%, perplexity {ppl(g):.3f}',flush=True)
for (a,s),y in zip(say,x[1:]): z=score(y).argmax(-1).tolist()[len(a)-1:-1]; print(f'written words the 32-bit original would also pick: {sum(p==q for p,q in zip(s,z))} of {len(s)}')
print(round(time.time()-t),'s')
