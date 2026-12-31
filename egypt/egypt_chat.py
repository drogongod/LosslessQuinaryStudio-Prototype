# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Chat with a converted Egyptian model. Usage: egypt_chat.py FOLDER [threads] [--card]
Runs on the processor, or with --card on an NVIDIA graphics card. Both give the same answers.
Type a line, get an answer. With --pipe, talks in JSON lines (used by the Studio window)."""
import sys,os,json,time
os.environ.setdefault('TRANSFORMERS_VERBOSITY','error')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import egypt_model as E
def main():
    a=[x for x in sys.argv[1:] if not x.startswith('--')]; card='--card' in sys.argv; pipe='--pipe' in sys.argv
    sys.stdout.reconfigure(encoding='utf-8'); sys.stdin.reconfigure(encoding='utf-8')
    def put(k,v): print(json.dumps({k:v}),flush=True) if pipe else print(v,end='' if k=='text' else '\n',flush=True)
    if not a: raise SystemExit('Usage: egypt_chat.py CONVERTED_FOLDER [threads] [--card]')
    try: from transformers import AutoTokenizer
    except ImportError: raise SystemExit('The "transformers" package is missing. Run Install.bat (Windows) or install.sh (Linux) first.')
    F=a[0]; m=E.Egypt(F,maxlen=2048,threads=int(a[1]) if len(a)>1 else E.THREADS,card=card); tok=AutoTokenizer.from_pretrained(F); put('ready',f'Ready. {m.weights/1e9:.2f} billion weights, {m.bytes/1e9:.2f} GB, base-5 whole-number math only. {m.where()}')
    load=lambda f: json.load(open(F+'/'+f,encoding='utf-8')) if os.path.exists(F+'/'+f) else {}
    cfg=load('config.json'); more=load('generation_config.json').get('eos_token_id') or []; more=[more] if isinstance(more,int) else more
    quiet=[v for k,v in cfg.items() if isinstance(v,int) and k.split('_')[0] in ('image','audio','video','boi','eoi','boa','eoa')]      # picture and sound markers: this engine only does text
    base=tok.chat_template is None                           # a model never taught to chat: it carries on your text instead
    if base: put('note','This is a base model without chat training. It carries on whatever text you give it.')
    ask=lambda: pipe or print('\nYou: ',end='',flush=True)
    stop={*more,tok.eos_token_id,tok.convert_tokens_to_ids('<|im_end|>'),tok.convert_tokens_to_ids('<|endoftext|>')}; talk=[]; fed=[]
    ask()
    for line in sys.stdin:
        q=json.loads(line)['say'] if pipe else line.strip()
        if not q: ask(); continue
        talk.append({'role':'user','content':q})
        words=lambda: list(tok(''.join(x['content'] for x in talk)).input_ids) if base else list(tok.apply_chat_template(talk,add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=False))
        if base and len(talk)>1: talk[-1]['content']='\n'+q
        ids=words()
        if len(ids)>1900: put('note','This talk is full. Starting a fresh one.'); talk=talk[-1:]; ids=words()
        if len(ids)>1900: put('note','That message is too long.'); talk=[]; put('done',''); ask(); continue
        if ids[:len(fed)]!=fed or len(fed)>=len(ids): m.reset(); fed=[]          # carry on where we were if nothing changed
        for i in ids[len(fed):-1]: m.step(i,False)
        fed=ids[:-1]; w=ids[-1]; out=[]; shown=''; t=time.time()
        while m.m.pos<2048 and len(out)<(60 if base else 400):
            w0=w; g=m.step(w); g[quiet]=-2**62; w=int(g.argmax()); fed.append(w0)
            if w in stop: break
            out.append(w); s=tok.decode(out)
            if not s.endswith('\ufffd'): put('text',s[len(shown):]); shown=s
        talk.append({'role':'assistant','content':tok.decode(out)}); pipe or print(); put('done',f'{len(out)/max(time.time()-t,1e-9):.1f} word-pieces a second')
        if m.on_card and not E.L.egypt5t_card_on(): m.on_card=0; put('note','The graphics card stopped answering. The processor has taken over; the answers are the same, only slower.')
        ask()
main()
