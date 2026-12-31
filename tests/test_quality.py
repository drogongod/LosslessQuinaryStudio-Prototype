# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""How much does a converted model lose? Reads the 32 test chats (never used while converting) in this engine and compares with the original's own choices.
test_quality.py original ORIGINAL_FOLDER FILE.npz      the original, in PyTorch, one layer in memory at a time
test_quality.py CONVERTED_FOLDER FILE.npz [chats]      a converted model, on the graphics card if there is one"""
import _here
import sys,json,time,math,numpy as np,egypt_model as E
def test_chats(src,L=600):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(src); talk=json.load(open(E.HERE+'/learning_chats.json',encoding='utf-8')); o=[]
    for r in talk[-(len(talk)*3//10):]:
        i=tok(tok.apply_chat_template([dict(role='user',content=r['q']),dict(role='assistant',content=r['a'])],tokenize=False),add_special_tokens=False).input_ids
        if len(i)>=L: o.append(i[:L])
    return np.array(o[:32],np.int64)
if sys.argv[1]=='original':
    import torch,egypt_shrink as K; from pathlib import Path
    src=sys.argv[2]; names={}; [names.update(E.open_safetensors(str(f))) for f in Path(src).glob('*.safetensors')]; D=E.design(json.load(open(src+'/config.json',encoding='utf-8'))); ids=test_chats(src); dev='cuda' if torch.cuda.is_available() else 'cpu'
    with torch.no_grad():
        B,layers,norm,fill,get=K.open_model(src,names,D,dev); t=torch.from_numpy(ids); X=torch.cat([B(t[i:i+4].to(dev),use_cache=False).last_hidden_state for i in range(0,len(t),4)]); seen=[l.seen for l in B.layers]
        for k,l in enumerate(layers):
            l.eval(); fill(l,f"{D['pre']}layers.{k}."); Y=[l(X[i:i+4],*seen[k][0],**seen[k][1]) for i in range(0,len(X),4)]; X=torch.cat([y[0] if isinstance(y,tuple) else y for y in Y]); l.to('meta')
        W=get('lm_head.weight') if 'lm_head.weight' in names else B.embed_tokens.weight; cap=D.get('cap',0); top=[]; loss=0
        for x,i in zip(X,t):
            z=(norm(x[None])@W.T).float()[0]; z=torch.tanh(z/cap)*cap if cap else z; top.append(z.argmax(-1).cpu().numpy()); loss+=torch.nn.functional.cross_entropy(z[:-1],i[1:].long().to(dev),reduction='sum').item()
    np.savez(sys.argv[3],ids=ids,top=np.array(top)); print(f'original: perplexity {math.exp(loss/(ids.size-len(ids))):.3f}, {ids.size} word-pieces')
else:
    a=np.load(sys.argv[2]); n=int(sys.argv[3]) if len(sys.argv)>3 else len(a['ids']); m=E.Egypt(sys.argv[1],maxlen=640,threads=E.THREADS,card=True); print(m.digits()+'. '+m.where(),flush=True); same=loss=0; t=time.time()
    for ids,top in zip(a['ids'][:n],a['top'][:n]):
        m.reset()
        for j,(i,w) in enumerate(zip(ids,top)):
            s=m.step(i); same+=int(s.argmax()==w)
            if j+1<len(ids): z=s/2**32; z-=z.max(); loss+=math.log(np.exp(z).sum())-z[ids[j+1]]
    N=n*len(ids); m.close(); print(f'RESULT {sys.argv[1]}: same next word {same/N*100:.1f}%, perplexity {math.exp(loss/(N-n)):.3f}, {N} word-pieces, {time.time()-t:.0f}s')
