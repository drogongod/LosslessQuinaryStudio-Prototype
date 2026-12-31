# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Small and Tiny: made-up Gemma and Qwen3 models are shrunk and run in this engine; the scores must match the same rounded weights
run by the standard library. Also: refusals, cleaning up, asking for the next word. Needs PyTorch, no download."""
import _here
try: import torch
except ImportError: print('SKIPPED: making Small and Tiny needs PyTorch, which is not installed here'); raise SystemExit(0)
import sys,os,shutil,tempfile,json,numpy as np,torch,egypt_model as E,egypt_shrink as K
from transformers import Qwen3Config,Qwen3ForCausalLM
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
torch.manual_seed(1); torch.set_grad_enabled(False); bad=[]; quiet=lambda t:None
def check(n,ok,i=''): print(('PASS ' if ok else 'FAIL ')+n,i,flush=True); bad.extend([] if ok else [n])
gemma=Gemma4TextConfig(vocab_size=640,hidden_size=128,intermediate_size=256,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,num_global_key_value_heads=1,head_dim=32,global_head_dim=64,attention_k_eq_v=True,sliding_window=8,
    layer_types=['sliding_attention','sliding_attention','full_attention'],hidden_size_per_layer_input=0,num_kv_shared_layers=0,enable_moe_block=False,use_bidirectional_attention=None,final_logit_softcapping=30.0,tie_word_embeddings=True,max_position_embeddings=512,pad_token_id=0,
    rope_parameters={'full_attention':{'rope_type':'proportional','partial_rotary_factor':.25,'rope_theta':1000000.0},'sliding_attention':{'rope_type':'default','rope_theta':10000.0}})
qwen=Qwen3Config(vocab_size=640,hidden_size=256,intermediate_size=384,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=32,tie_word_embeddings=False,max_position_embeddings=512)
d=tempfile.mkdtemp()
try:
    for name,c,kind in (('Gemma 4',gemma,Gemma4ForCausalLM),('Qwen3 with its own output table',qwen,Qwen3ForCausalLM)):
        m=kind(c)
        for n,p in m.named_parameters(): p.copy_(torch.randn_like(p)*(1/p.shape[-1]**.5) if p.ndim==2 else 1+.3*torch.rand_like(p))
        for n,b in m.named_buffers():
            if n.endswith('layer_scalar'): b.fill_(.7)
        a=f'{d}/{kind.__name__}'; m.to(torch.bfloat16).save_pretrained(a); load=lambda: kind.from_pretrained(a,dtype=torch.float32,attn_implementation='eager').eval(); ids=torch.randint(1,640,(40,)); learn=torch.randint(1,640,(16,64)); rel=lambda A,B: float(np.median(np.linalg.norm(A-B,axis=1)/np.linalg.norm(B,axis=1))); size={}
        E.convert(a,a+'_lossless',log=quiet); size['lossless']=os.path.getsize(a+'_lossless/'+E.NAME)
        for mode in K.MODES:
            b=a+'_'+mode; kept={}; K.shrink(a,b,mode,quiet,learn,kept); size[mode]=os.path.getsize(b+'/'+E.NAME); m=load(); own=m(ids[None]).logits[0].numpy(); names=dict(m.named_parameters())
            for n,w in kept.items(): names[n if n in names else n.replace('model.language_model.','model.')].copy_(w.float())
            R=m(ids[None]).logits[0].numpy(); out=[]
            for card in (False,True):
                e=E.Egypt(b,maxlen=128,threads=4,card=card)
                if card and not e.on_card: print('SKIP graphics card:',e.card.why); e.close(); continue
                G=np.array([e.step(int(i)).copy() for i in ids]); e.reset(); [e.step(int(i),False) for i in ids[:-1]]; first=e.next(int(ids[-1])); again=G[-1].copy(); again[first]=-2**62
                e.reset(); [e.step(int(i),False) for i in ids[:-1]]; second=e.next(int(ids[-1]),{first}); more=[e.next(second) for _ in range(5)]; out.append((G.tobytes(),first,second,tuple(more))); said=e.digits(); e.close()
            G=G/2**32; r=rel(G,R); check(f'{name}, {mode}: the engine gives the scores of the rounded weights',r<.06 and rel(own,R)>2*r,f'{r*100:.1f}% off; the original weights are {rel(own,R)*100:.0f}% off; {said}')
            check(f'{name}, {mode}: likeliest word, and the next one if that word is not allowed',first==G[-1].argmax() and second==again.argmax())
            if len(out)==2: check(f'{name}, {mode}: processor and card agree to the last digit',out[0]==out[1])
        check(f'{name}: each version is smaller than the last',size['lossless']>size['small']>size['tiny'],str(size))
    a=d+'/Gemma4ForCausalLM'; b=d+'/x'
    def refused(n,word,f):
        try: f(); why='it was accepted'
        except SystemExit as e: why=str(e)
        except KeyboardInterrupt: why='stopped'
        check(n,word in why and not os.path.exists(b+'/'+E.NAME+'.part'),why)
    refused('will not write over an existing model','not empty',lambda: K.shrink(a,a+'_small','small',quiet,learn))
    def stop(t):
        if 'parts' in t: raise KeyboardInterrupt
    refused('stopping halfway leaves no half file','stopped',lambda: K.shrink(a,b,'tiny',stop,learn))
    t=K.torch; K.torch=None; refused('without PyTorch it says what to do','Add Small and Tiny',lambda: K.shrink(a,b,'tiny',quiet,learn)); K.torch=t
finally: shutil.rmtree(d,ignore_errors=True)
print('RESULT',bad or 'ok'); sys.exit(bool(bad))
