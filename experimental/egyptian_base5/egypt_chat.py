# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Chat with a converted Egyptian model. Usage: egypt_chat.py FOLDER [threads]
Type a line, get an answer. With --pipe, talks in JSON lines (used by the Studio window)."""
import sys,os,json,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import egypt_model as E
def main():
    a=[x for x in sys.argv[1:] if x!='--pipe']; pipe='--pipe' in sys.argv
    sys.stdout.reconfigure(encoding='utf-8'); sys.stdin.reconfigure(encoding='utf-8')
    def put(k,v): print(json.dumps({k:v}),flush=True) if pipe else print(v,end='' if k=='text' else '\n',flush=True)
    from transformers import AutoTokenizer
    F=a[0]; m=E.Egypt(F,maxlen=2048,threads=int(a[1]) if len(a)>1 else E.THREADS); tok=AutoTokenizer.from_pretrained(F); put('ready',f'Ready. {m.weights/1e9:.2f} billion weights, {m.bytes/1e9:.2f} GB, base-5 whole-number math only.')
    stop={tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>'),tok.convert_tokens_to_ids('<|endoftext|>')}; talk=[]; fed=[]
    for line in sys.stdin:
        q=json.loads(line)['say'] if pipe else line.strip()
        if not q: continue
        talk.append({'role':'user','content':q})
        ids=list(tok.apply_chat_template(talk,add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False))
        if len(ids)>1900: put('note','This talk is full. Starting a fresh one.'); talk=talk[-1:]; ids=list(tok.apply_chat_template(talk,add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False))
        if len(ids)>1900: put('note','That message is too long.'); talk=[]; put('done',''); continue
        if ids[:len(fed)]!=fed or len(fed)>=len(ids): m.reset(); fed=[]          # carry on where we were if nothing changed
        for i in ids[len(fed):-1]: m.step(i,False)
        fed=ids[:-1]; w=ids[-1]; out=[]; shown=''; t=time.time()
        while m.m.pos<2048 and len(out)<400:
            w0=w; w=int(m.step(w).argmax()); fed.append(w0)
            if w in stop: break
            out.append(w); s=tok.decode(out)
            if not s.endswith('\ufffd'): put('text',s[len(shown):]); shown=s
        talk.append({'role':'assistant','content':tok.decode(out)}); put('done',f'{len(out)/max(time.time()-t,1e-9):.1f} word-pieces a second')
main()
