# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""The original model on the same processor, one word at a time, same Windows setting. Usage: speed_original.py 16|32 THREADS"""
import os,sys; os.environ['OMP_NUM_THREADS']=sys.argv[2]
import egypt_model,torch,time; from transformers import AutoModelForCausalLM; torch.set_num_threads(int(sys.argv[2])); torch.set_grad_enabled(False)
m=AutoModelForCausalLM.from_pretrained(os.environ['EGYPT_MODEL'],dtype=torch.bfloat16 if sys.argv[1]=='16' else torch.float32).eval(); c=None; t=[]
for i in range(14): a=time.perf_counter(); o=m(torch.tensor([[100]]),past_key_values=c,use_cache=True); c=o.past_key_values; t.append(time.perf_counter()-a)
t=t[2:]; print(f'original {sys.argv[1]}-bit, {sys.argv[2]} threads: best {1/min(t):.2f}, average {len(t)/sum(t):.2f} word-pieces/s',flush=True)
