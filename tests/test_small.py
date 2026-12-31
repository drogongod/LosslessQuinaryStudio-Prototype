# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""A tiny made-up Gemma with an 8-word attention window: converts it and compares 60 words with the standard library. Needs no download."""
import _here
import tempfile,shutil,os,numpy as np,torch,egypt_model as E
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
torch.manual_seed(1); torch.set_grad_enabled(False); bad=[]
c=Gemma4TextConfig(vocab_size=640,hidden_size=128,intermediate_size=256,num_hidden_layers=6,num_attention_heads=4,num_key_value_heads=2,num_global_key_value_heads=1,head_dim=32,global_head_dim=64,attention_k_eq_v=True,sliding_window=8,
    layer_types=['sliding_attention','sliding_attention','full_attention']*2,hidden_size_per_layer_input=0,num_kv_shared_layers=0,enable_moe_block=False,use_bidirectional_attention=None,final_logit_softcapping=30.0,tie_word_embeddings=True,max_position_embeddings=512,pad_token_id=0,
    rope_parameters={'full_attention':{'rope_type':'proportional','partial_rotary_factor':.25,'rope_theta':1000000.0},'sliding_attention':{'rope_type':'default','rope_theta':10000.0}})
m=Gemma4ForCausalLM(c)
for n,p in m.named_parameters(): p.copy_(torch.randn_like(p)*.15 if p.ndim==2 else 1+.3*torch.rand_like(p))
for n,b in m.named_buffers():
    if n.endswith('layer_scalar'): b.fill_(.7)
d=tempfile.mkdtemp()
try:
    m=m.to(torch.bfloat16); m.save_pretrained(d+'/a'); E.convert(d+'/a',d+'/b',log=lambda x:None); m=Gemma4ForCausalLM.from_pretrained(d+'/a',dtype=torch.float32,attn_implementation='eager').eval()
    ids=torch.randint(1,640,(60,)); R=m(ids[None]).logits[0].numpy(); e=E.Egypt(d+'/b',maxlen=64,threads=4); G=np.array([e.step(int(i))/2**32 for i in ids]); D=np.linalg.norm(G-R,axis=1)/np.linalg.norm(R,axis=1)
    rel=lambda A,B: float(np.median((np.linalg.norm(A-B,axis=1)/np.linalg.norm(B,axis=1))[10:])); off={}
    for w in (7,9): m.config.sliding_window=w; off[w]=rel(G,m(ids[None]).logits[0].numpy())
    b=Gemma4ForCausalLM.from_pretrained(d+'/a',dtype=torch.bfloat16,attn_implementation='eager').eval(); lib=rel(b(ids[None]).logits[0].float().numpy(),R); e.close(); del e
    # A random model magnifies rounding: judge by a wrong window and by the library's own 16-bit run, not by exact scores.
    for n,ok,i in (('same scores inside the window',D[:8].max()<.01,f'{D[:8].max()*100:.2f}%'),('same scores past the window',rel(G,R)<.02,f'typically {rel(G,R)*100:.2f}% off; the library at 16 bits {lib*100:.0f}%'),
                   ('a window one word shorter or longer does not match',min(off.values())>.2,' '.join(f'{k}: {v*100:.0f}% off' for k,v in off.items()))): print('PASS' if ok else 'FAIL',n,i); bad+=[] if ok else [n]
finally: shutil.rmtree(d,ignore_errors=True)
print('RESULT',bad or 'ok'); __import__('sys').exit(bool(bad))
