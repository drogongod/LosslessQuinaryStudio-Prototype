# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Drives the real Studio window: refuses bad choices, cancels a conversion, converts, then holds the same talk on each engine.
Usage: test_window.py ORIGINAL_FOLDER NEW_FOLDER [small|tiny]   (if NEW_FOLDER already holds a converted model, only the chat is tested)"""
import _here
import os,sys,time,tkinter as tk,studio as S
r=tk.Tk(); r.geometry('900x640'); t=S.Studio(r); bad=[]; said={}; src,dst=map(os.path.abspath,sys.argv[1:3]); kind=(sys.argv[3:]+['convert'])[0]; t.kind.set(kind); t._kind_changed()
text=lambda box:box.get('1.0',tk.END)
def wait(name,f,s):
    e=time.time()+s
    while time.time()<e and not f(): r.update(); time.sleep(.02)
    ok=bool(f()); print('PASS' if ok else 'FAIL',name,flush=True); bad.extend([] if ok else [name])
def clear(box): box.config(state=tk.NORMAL); box.delete('1.0',tk.END); box.config(state=tk.DISABLED)
on=[]
for k in ('convert','small','tiny'): t.kind.set(k); t._kind_changed(); on.append((t.sleep.get(),str(t.sleep_box['state'])))
wait('sleep: never for Lossless, a choice for Small, on for Tiny',lambda:on==[(False,'disabled'),(False,'normal'),(True,'normal')],1); t.kind.set(kind); t._kind_changed()
L=t.convert_log; t.convert(); wait('asks for both folders',lambda:'Choose both' in text(L),2)
t.source.set(src); t.target.set(src); t.convert(); wait('refuses to write into the original',lambda:'not empty' in text(L) and not t.job,30)
t.toggle(); wait('explains a missing model',lambda:'no model.egypt5' in text(t.talk),2)
if not os.path.exists(dst+'/model.egypt5'):
    half=dst+'/model.egypt5.part'; t.target.set(dst); clear(L); t.convert(); wait('conversion starts',lambda:os.path.exists(half) and t.progress['value']>1,60); t.stop_convert()
    wait('cancel stops it and cleans up',lambda:'Cancelled' in text(L) and not t.job and not os.path.exists(half),20)
    a=time.time(); t.convert(); wait('converts after the cancel',lambda:('a lossless one-to-one conversion' if kind=='convert' else 'This copy is lossy') in text(L) and not t.job,2400); print(f'    {time.time()-a:.0f}s'); print(text(L).strip())
    wait('offers the new model for chat',lambda:t.model.get()==dst,2)
t.model.set(dst); done=lambda n:text(t.talk).count('a second)')>=n and str(t.send_button['state'])=='normal'
for w,n in (('--cpu','processor'),('--card','graphics card'))[:1+S.built('egypt_card')]:
    clear(t.talk); t.where.set(w); t.toggle(); wait(n+': loads and says where it runs',lambda:str(t.send_button['state'])=='normal' and 'Runs on the '+n in text(t.talk),90)
    for i,q in enumerate(('My name is Sam. Reply with one short sentence.','What is my name?')): t.say.insert(0,q); t.send(); wait(n+': answers',lambda:done(i+1),60)
    said[n]=[x for x in text(t.talk).split('\n') if x.startswith('Model:')]; print('    ',said[n],[x for x in text(t.talk).split('\n') if 'a second)' in x])
    p=t.chat; t.toggle(); p.wait(10); wait(n+': closes',lambda:'Model closed' in text(t.talk),5)
v=list(said.values()); ok=len(v[0])==2 and all(x==v[0] for x in v) and 'Sam' in v[0][1]; print('PASS' if ok else 'FAIL','same answers from every engine, and it remembers the talk'); bad+=[] if ok else ['answers']
t.toggle(); p=t.chat; r.update(); r.destroy(); p.wait(10); print('PASS closing the window closes the model'); print('RESULT',bad or 'ok'); sys.exit(bool(bad))
