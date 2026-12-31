# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Speed and energy for each word-piece while a model writes one long answer. Windows with an Intel or AMD processor and an NVIDIA card.
test_energy.py ours FOLDER card|cpu THREADS
test_energy.py llama MODEL.gguf LAYERS_ON_CARD THREADS LLAMA_SERVER.exe      the same question in llama.cpp, for comparison
Counts the whole processor chip and the whole card, not the screen, memory or drives. Loading and reading the question are not counted.
Close other programs first. Idle power is measured just before, with no model loaded."""
import _here
import sys,time,json,subprocess,urllib.request; from energy import Meter
a=sys.argv[1:]; N=200; Q='Write a long, detailed story about a lighthouse keeper who learns to bake bread.'; time.sleep(3)
with Meter() as idle: time.sleep(8)
if a[0]=='ours':
    import egypt_model as E; from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(a[1]); m=E.Egypt(a[1],maxlen=N+100,threads=int(a[3]),card=a[2]=='card'); g=m.say(t.apply_chat_template([dict(role='user',content=Q)],add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=False),N+21); [next(g) for _ in range(20)]
    with Meter() as M: k=sum(1 for _ in g)
    note=m.digits()+'. '+m.where(); m.close()
else:
    s=subprocess.Popen([a[4],'-m',a[1],'-ngl',a[2],'-t',a[3],'-c','2048','-np','1','--port','8178','--host','127.0.0.1','-fa','on'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def ask(k): r=urllib.request.Request('http://127.0.0.1:8178/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=Q)],max_tokens=k,temperature=0,ignore_eos=True,cache_prompt=True,chat_template_kwargs=dict(enable_thinking=False))).encode(),{'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=900))
    try:
        for _ in range(300):
            try: urllib.request.urlopen('http://127.0.0.1:8178/health',timeout=2); break
            except OSError: assert s.poll() is None,'llama.cpp could not start: too many layers for this card?'; time.sleep(1)
        ask(16)
        with Meter() as M: k=ask(N)['usage']['completion_tokens']
        note=f'llama.cpp, {a[2]} layers on the card'
    finally: s.kill()
j=(M.cpu+M.card)/k; base=(idle.cpu_w+idle.card_w)*M.time/k
print(f'{k/M.time:.1f} a second, {j:.2f} joules each ({j-base:.2f} above idle); processor {M.cpu_w:.0f} W, card {M.card_w:.0f} W, idle {idle.cpu_w:.0f}+{idle.card_w:.0f} W. {note}')
