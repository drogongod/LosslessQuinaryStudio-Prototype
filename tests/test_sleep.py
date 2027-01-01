# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Sleep: made-up models are made Small and Tiny with and without it. The file must be exactly as big, the scales the same, the answers
closer to the original on text it never practised on, and processor and card must still agree. Needs PyTorch and an NVIDIA card, no download."""
import _here
try: import torch
except ImportError: print('SKIPPED: sleep needs PyTorch, which is not installed here'); raise SystemExit(0)
if not torch.cuda.is_available(): print('SKIPPED: sleep needs an NVIDIA graphics card'); raise SystemExit(0)
import os,re,tempfile,shutil,hashlib,numpy as np,egypt_model as E,egypt_shrink as K,egypt_sleep as Z
from transformers import Qwen3Config,Qwen3ForCausalLM
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
torch.manual_seed(1); torch.set_grad_enabled(False); bad=[]; said=[]; nights=0
def check(n,ok,i=''): print(('PASS ' if ok else 'FAIL ')+n,i,flush=True); bad.extend([] if ok else [n])
gemma=Gemma4TextConfig(vocab_size=640,hidden_size=128,intermediate_size=256,num_hidden_layers=6,num_attention_heads=4,num_key_value_heads=2,num_global_key_value_heads=1,head_dim=32,global_head_dim=64,attention_k_eq_v=True,
    layer_types=['sliding_attention','sliding_attention','full_attention']*2,hidden_size_per_layer_input=0,num_kv_shared_layers=0,enable_moe_block=False,use_bidirectional_attention=None,final_logit_softcapping=30.0,tie_word_embeddings=True,sliding_window=64,max_position_embeddings=512,
    rope_parameters={'full_attention':{'rope_type':'proportional','partial_rotary_factor':.25,'rope_theta':1000000.0},'sliding_attention':{'rope_type':'default','rope_theta':10000.0}})
qwen=Qwen3Config(vocab_size=640,hidden_size=256,intermediate_size=384,num_hidden_layers=6,num_attention_heads=4,num_key_value_heads=2,head_dim=32,tie_word_embeddings=False,max_position_embeddings=512)
d=tempfile.mkdtemp()
def far(a,b): p=torch.tensor(a).log_softmax(-1); q=torch.tensor(b).log_softmax(-1); return (p.exp()*(p-q)).sum(-1).mean().item()
try:
    for name,c,kind in (('Gemma 4',gemma,Gemma4ForCausalLM),('Qwen3 with its own output table',qwen,Qwen3ForCausalLM)):
        m=kind(c)
        for n,p in m.named_parameters(): p.copy_(torch.randn_like(p)*(1/p.shape[-1]**.5) if p.ndim==2 else 1+.3*torch.rand_like(p))
        for n,b in m.named_buffers():
            if n.endswith('layer_scalar'): b.fill_(.7)
        a=f'{d}/{kind.__name__}'; m.to(torch.bfloat16).save_pretrained(a); m=kind.from_pretrained(a,dtype=torch.float32,attn_implementation='eager').eval(); learn=torch.randint(1,640,(136,400)); new=torch.randint(1,640,(24,96)); own=m(new).logits.numpy()
        before=hashlib.sha256(open(a+'/model.safetensors','rb').read()).hexdigest()
        for mode in K.MODES:
            got={}; scales={}
            for sleep in (False,True):
                b=f'{a}_{mode}_{sleep}'; K.shrink(a,b,mode,said.append,learn,sleep=sleep); out=[]
                for card in (False,True):
                    e=E.Egypt(b,maxlen=128,threads=4,card=card)
                    if card and not e.on_card: e.close(); continue
                    z=[]
                    for t in new: e.reset(); z.append([e.step(int(i)).copy() for i in t])
                    out.append(np.array(z)); e.close()
                if len(out)==2: check(f'{name}, {mode}, sleep {sleep}: processor and card agree to the last digit',(out[0]==out[1]).all())
                got[sleep]=(os.path.getsize(b+'/'+E.NAME),[far(x,y/2**32) for x,y in zip(own,out[0])])
            check(f'{name}, {mode}: sleep does not make the file bigger',got[True][0]==got[False][0],str(got[True][0]))
            k=np.array(got[True][1])-np.array(got[False][1]); sure=2*k.std()/len(k)**.5      # Tiny must be clearly closer. Small gains less, so it must not be clearly further
            check(f'{name}, {mode}: '+('closer to' if mode=='tiny' else 'not further from')+' the original on text it never saw',k.mean()+sure<0 if mode=='tiny' else k.mean()-sure<=0,f'{np.mean(got[False][1]):.4f} -> {np.mean(got[True][1]):.4f}, better on {(k<0).sum()} of {len(k)} texts')
        start=[]                                                 # the nap is the same however many layers heal afterwards, so the healing must start from the same place
        for Z.LAST in (1,4): said.clear(); K.shrink(a,f'{a}_last{Z.LAST}','tiny',said.append,learn,sleep=True); start.append(float(re.search(r'before ([\d.]+)',' '.join(said))[1])); nights+=sum('night' in s for s in said)
        check(f'{name}: the last layers nap on their own input',abs(start[0]-start[1])<.05*start[0],str(start))
        check(f'{name}: the original was only read',hashlib.sha256(open(a+'/model.safetensors','rb').read()).hexdigest()==before)
    check('the healing sleep ran',nights==4*4,str(nights))
finally: shutil.rmtree(d,ignore_errors=True)
print('FAILED: '+', '.join(bad) if bad else 'ALL PASS'); raise SystemExit(bool(bad))
