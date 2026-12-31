# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""The converter's "Egyptian (exact)" tab. Heavy work runs in separate programs so the window stays responsive."""
import os,sys,json,queue,subprocess,threading,tkinter as tk
from tkinter import ttk,filedialog
HERE=os.path.dirname(os.path.abspath(__file__)); QUIET=getattr(subprocess,'CREATE_NO_WINDOW',0)
class EgyptTab:
    def __init__(s,parent):
        s.q=queue.Queue(); s.job=s.chat=None; s.busy=False; s.root=parent
        a=ttk.LabelFrame(parent,text=' Convert: every weight kept exactly, stored as base-5 digits ',padding=8); a.pack(fill=tk.X)
        s.src=tk.StringVar(); s.dst=tk.StringVar(); s.model=tk.StringVar(); a.columnconfigure(1,weight=1)
        for r,(t,v) in enumerate((('Original model folder',s.src),('New empty folder',s.dst))):
            ttk.Label(a,text=t,width=22).grid(row=r,column=0,sticky=tk.W); ttk.Entry(a,textvariable=v).grid(row=r,column=1,sticky=tk.EW,pady=2); ttk.Button(a,text='Browse...',command=lambda v=v:s.pick(v)).grid(row=r,column=2,padx=4)
        s.go=ttk.Button(a,text='Convert and check every weight',command=s.convert); s.go.grid(row=2,column=1,sticky=tk.W,pady=4)
        ttk.Label(a,text='Takes Qwen3- and Gemma-4-type models stored as BF16. Result is about 57 to 68% of the original size.').grid(row=3,column=0,columnspan=3,sticky=tk.W)
        b=ttk.LabelFrame(parent,text=' Chat: runs straight from the base-5 file, whole-number math only ',padding=8); b.pack(fill=tk.BOTH,expand=True,pady=6)
        f=ttk.Frame(b); f.pack(fill=tk.X); ttk.Label(f,text='Converted folder',width=22).pack(side=tk.LEFT); ttk.Entry(f,textvariable=s.model).pack(side=tk.LEFT,fill=tk.X,expand=True)
        ttk.Button(f,text='Browse...',command=lambda:s.pick(s.model)).pack(side=tk.LEFT,padx=4); s.load=ttk.Button(f,text='Load',command=s.toggle); s.load.pack(side=tk.LEFT)
        f=ttk.Frame(b); f.pack(fill=tk.X,side=tk.BOTTOM); s.say=ttk.Entry(f); s.say.pack(side=tk.LEFT,fill=tk.X,expand=True); s.say.bind('<Return>',lambda e:s.send()); s.btn=ttk.Button(f,text='Send',command=s.send,state=tk.DISABLED); s.btn.pack(side=tk.LEFT,padx=4)
        f=ttk.Frame(b); f.pack(fill=tk.X); s.where=tk.StringVar(value='--cpu'); ttk.Label(f,text='Run it on',width=22).pack(side=tk.LEFT)
        for t,v in (('Processor','--cpu'),('Graphics card (NVIDIA)','--card')): ttk.Radiobutton(f,text=t,variable=s.where,value=v,command=s.switch).pack(side=tk.LEFT,padx=(0,12))
        ttk.Label(f,text='Same answers from both.').pack(side=tk.LEFT)
        s.log=tk.Text(b,height=12,wrap=tk.WORD,state=tk.DISABLED,font=('Segoe UI',10)); s.log.pack(fill=tk.BOTH,expand=True,pady=6)
        parent.bind('<Destroy>',lambda e:e.widget is parent and s.stop()); s.tick()
    def pick(s,v):
        d=filedialog.askdirectory()
        if d: v.set(d)
    def put(s,t): s.log.config(state=tk.NORMAL); s.log.insert(tk.END,t); s.log.see(tk.END); s.log.config(state=tk.DISABLED)
    def start(s,args,kind,talk=False):
        e=dict(os.environ,PYTHONIOENCODING='utf-8'); p=subprocess.Popen([sys.executable,'-u',*args],stdin=subprocess.PIPE if talk else subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace',env=e,creationflags=QUIET); err=[]
        t=threading.Thread(target=lambda:err.extend(p.stderr),daemon=True); t.start()
        def read():
            for l in p.stdout: s.q.put((kind,p,l.rstrip('\n')))
            p.wait(); t.join(); s.q.put((kind+' end',p,''.join(err[-3:]).strip() if p.returncode else ''))
        threading.Thread(target=read,daemon=True).start(); return p
    def ready(s):
        if os.path.exists(HERE+'/egypt_model'+('.dll' if os.name=='nt' else '.so')): return True
        s.put('The Egyptian engine is not built yet. Run build_native_dlls.bat once, then try again.\n'); return False
    def convert(s):
        if s.job or not s.ready(): return
        if not s.src.get() or not s.dst.get(): return s.put('Choose both folders first.\n')
        s.go.config(state=tk.DISABLED); s.job=s.start([HERE+'/egypt_model.py','convert',s.src.get(),s.dst.get()],'job')
    def switch(s):
        if s.chat: s.put('Close the model and load it again to switch.\n')
    def toggle(s):
        if s.chat: return s.stop()
        if not s.ready(): return
        if not os.path.exists(s.model.get()+'/model.egypt5'): return s.put('That folder has no model.egypt5 file. Convert a model first.\n')
        if s.where.get()=='--card' and not os.path.exists(HERE+'/egypt_card'+('.dll' if os.name=='nt' else '.so')): return s.put('The graphics card engine is not built yet. Run build_native_dlls.bat once (it needs the NVIDIA CUDA toolkit), or choose Processor.\n')
        s.put('Loading...\n'); s.load.config(text='Close'); s.chat=s.start([HERE+'/egypt_chat.py',s.model.get(),'--pipe',s.where.get()],'chat',True)
    def stop(s):
        if s.chat: s.chat.kill()
        s.chat=None; s.busy=False
        try: s.load.config(text='Load'); s.btn.config(state=tk.DISABLED)
        except tk.TclError: pass
    def send(s):
        t=s.say.get().strip()
        if not t or not s.chat or str(s.btn['state'])=='disabled': return
        s.say.delete(0,tk.END); s.put('\nYou: '+t+'\nModel: '); s.btn.config(state=tk.DISABLED); s.chat.stdin.write(json.dumps({'say':t})+'\n'); s.chat.stdin.flush()
    def tick(s):
        try:
            while True:
                k,p,l=s.q.get_nowait()
                if k=='job': s.put(l+'\n')
                elif k=='job end':
                    if l: s.put('Stopped: '+l+'\n')
                    else: s.model.set(s.dst.get())
                    s.job=None; s.go.config(state=tk.NORMAL)
                elif p is not s.chat: continue
                elif k=='chat end': s.put('\nChat closed. '+l+'\n'); s.stop()
                else:
                    for a,b in json.loads(l).items():
                        if a=='text': s.put(b)
                        elif a=='note': s.put(b+'\n')
                        else: s.put(('' if a=='ready' else '\n')+(f'({b})' if a=='done' and b else b)+'\n'); s.btn.config(state=tk.NORMAL)
        except queue.Empty: pass
        s.root.after(60,s.tick)
