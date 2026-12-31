# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Speed of the ORIGINAL model in PyTorch/Transformers, one word at a time, with the same full-speed Windows setting this engine uses
(without it Windows may park a background program on slow cores and make the original look bad). Usage: speed_original.py ORIGINAL_FOLDER"""
import _here
import egypt_model,sys,time,torch                     # importing egypt_model asks Windows for full speed
from transformers import AutoModelForCausalLM; torch.set_grad_enabled(False)
runs=[('cpu',torch.float32,8),('cpu',torch.float32,16),('cpu',torch.float32,24),('cpu',torch.bfloat16,8)]
if torch.cuda.is_available(): runs.insert(0,('cuda',torch.bfloat16,8))
for dev,dt,th in runs:
    torch.set_num_threads(th); m=AutoModelForCausalLM.from_pretrained(sys.argv[1],dtype=dt).to(dev).eval(); c=None; b=[]
    for i in range(44 if dev=='cuda' else 16):
        t=time.perf_counter(); o=m(torch.tensor([[100]],device=dev),past_key_values=c,use_cache=True); c=o.past_key_values; o.logits.argmax().item(); b.append(time.perf_counter()-t)
    b=sorted(b[4:]); print(f'original, {dev}, {str(dt)[6:]}, {th} threads: middle {1/b[len(b)//2]:.1f} word-pieces/s, best {1/b[0]:.1f}',flush=True); del m,c
