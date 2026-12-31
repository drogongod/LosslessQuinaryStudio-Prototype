# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Is this copy healthy? A tiny made-up Qwen3 model is converted, checked and run. Needs only numpy and takes a few seconds.
The scores are whole numbers, so every computer must get exactly the same ones: their fingerprint is compared with the author's."""
import _here
import sys,os,json,shutil,tempfile,hashlib,numpy as np
import egypt_model as E
EXPECT='dea744c909aea2547f0be25c50f1300718b0fd92fa85c5ca6d511879b1ebb52b'
bad=[]; r=np.random.default_rng(7); d=tempfile.mkdtemp()
def check(n,ok,i=''): print(('PASS ' if ok else 'FAIL ')+n,i,flush=True); bad.extend([] if ok else [n])
def weights(*shape):                                    # random BF16 numbers, sizes about 2^-7 to 2^-2
    n=int(np.prod(shape)); return (r.integers(0,2,n)<<15|r.integers(119,125,n)<<7|r.integers(0,128,n)).astype(np.uint16).reshape(shape)
def save(path,T,kind='BF16'):
    h={}; at=0
    for n,a in T.items(): h[n]={'dtype':kind,'shape':list(a.shape),'data_offsets':[at,at+a.nbytes]}; at+=a.nbytes
    j=json.dumps(h).encode(); j+=b' '*(-len(j)%8)
    with open(path,'wb') as f: f.write(len(j).to_bytes(8,'little')+j); [f.write(a.tobytes()) for a in T.values()]
def refused(name,word,src,dst):
    try: E.convert(src,dst,log=lambda t:None); why='it was accepted'
    except SystemExit as e: why=str(e)
    check(name,word in why and not os.path.exists(dst+'/'+E.NAME+'.part'),'' if word in why else why)
try:
    a,b=d+'/original',d+'/converted'; os.mkdir(a)
    c=dict(model_type='qwen3',hidden_act='silu',hidden_size=128,intermediate_size=384,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,head_dim=32,vocab_size=500,rms_norm_eps=1e-6,rope_theta=1000000,tie_word_embeddings=True)
    json.dump(c,open(a+'/config.json','w')); H,I=128,384; T={'model.embed_tokens.weight':weights(500,H),'model.norm.weight':weights(H)&0x7fff}
    for i in range(3):
        for n,s in (('self_attn.q_proj',(128,H)),('self_attn.k_proj',(64,H)),('self_attn.v_proj',(64,H)),('self_attn.o_proj',(H,128)),('mlp.gate_proj',(I,H)),('mlp.up_proj',(I,H)),('mlp.down_proj',(H,I))): T[f'model.layers.{i}.{n}.weight']=weights(*s)
        for n,s in (('input_layernorm',H),('post_attention_layernorm',H),('self_attn.q_norm',32),('self_attn.k_norm',32)): T[f'model.layers.{i}.{n}.weight']=(r.integers(126,129,s)<<7|r.integers(0,128,s)).astype(np.uint16)
    refused('a folder without a model is refused','no .safetensors',a,b)
    save(a+'/model.safetensors',T,'F16'); refused('weights in another number type are refused','BF16',a,b)
    json.dump(dict(c,model_type='llama'),open(a+'/config.json','w')); refused('an unknown model design is refused','Only plain Qwen3',a,b)
    json.dump(dict(c,intermediate_size=300),open(a+'/config.json','w')); refused('a size the engine can not run is refused before converting','multiples of 128',a,b); json.dump(c,open(a+'/config.json','w'))
    json.dump(dict(c,num_key_value_heads=4),open(a+'/config.json','w')); save(a+'/model.safetensors',T); refused('settings that do not match the tables are refused','config.json says',a,b); json.dump(c,open(a+'/config.json','w'))
    before=hashlib.sha256(open(a+'/model.safetensors','rb').read()).hexdigest()
    real=E.check; E.check=lambda p: (_ for _ in ()).throw(SystemExit('NOT EXACT')); refused('a failed conversion leaves no half file','NOT EXACT',a,b); E.check=real
    E.convert(a,b,log=lambda t:None); check('converts, after an earlier failure in the same folder',os.path.exists(b+'/'+E.NAME))
    check('the original file was not changed',before==hashlib.sha256(open(a+'/model.safetensors','rb').read()).hexdigest())
    refused('will not write over an existing model','not empty',a,b); out={}
    for name,threads,card in (('1 thread',1,False),('4 threads',4,False),('graphics card',4,True)):
        m=E.Egypt(b,maxlen=64,threads=threads,card=card)
        if card and not m.on_card: print('SKIP graphics card:',m.card.why)
        else: out[name]=hashlib.sha256(np.array([m.step(i*37%500) for i in range(40)]).tobytes()).hexdigest()
        m.close(); del m
    check('same whole numbers from '+', '.join(out),len(set(out.values()))==1); check('same whole numbers as on the author\'s computer',EXPECT in out.values(),out['1 thread'])
    p=b+'/'+E.NAME; x=bytearray(open(p,'rb').read()); h,_=E.read(p); at=len(x)-h['bytes']+h['parts']['model.embed_tokens.weight|blocks'][2]+5; x[at]^=1; open(b+'/broken','wb').write(x)
    try: E.check(b+'/broken'); check('one wrong bit is noticed',False)
    except SystemExit: check('one wrong bit is noticed',True)
finally: shutil.rmtree(d,ignore_errors=True)
print('RESULT',bad or 'ok'); sys.exit(bool(bad))
