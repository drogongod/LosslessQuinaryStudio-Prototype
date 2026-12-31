# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Opens only the Egyptian tab, refuses a bad convert, then loads a converted model on each engine and holds the same two-message chat.
Usage: test_tab.py CONVERTED_FOLDER   (the graphics card is tested when its engine is built)"""
import os,sys,time,tkinter as tk,studio_tab as T
r=tk.Tk(); r.geometry('900x620'); f=tk.Frame(r); f.pack(fill=tk.BOTH,expand=True); t=T.EgyptTab(f); text=lambda:t.log.get('1.0',tk.END); bad=[]; said={}
def wait(name,f,s):
    e=time.time()+s
    while time.time()<e and not f(): r.update(); time.sleep(.02)
    ok=bool(f()); print('PASS' if ok else 'FAIL',name,flush=True); bad.extend([] if ok else [name])
done=lambda n:text().count('a second)')>=n and str(t.btn['state'])=='normal'
def clear(): t.log.config(state=tk.NORMAL); t.log.delete('1.0',tk.END); t.log.config(state=tk.DISABLED)
t.src.set(sys.argv[1]); t.dst.set(sys.argv[1]); t.convert(); wait('refuses to write into a folder that is not empty',lambda:'not empty' in text() and not t.job,20)
t.model.set(sys.argv[1]); card=os.path.exists(T.HERE+'/egypt_card'+('.dll' if os.name=='nt' else '.so'))
for w,n in (('--cpu','processor'),('--card','graphics card'))[:1+card]:
    clear(); t.where.set(w); t.toggle(); wait(n+': loads the base-5 file and says where it runs',lambda:str(t.btn['state'])=='normal' and 'Runs on the '+n in text(),40)
    t.say.insert(0,'My name is Sam. Reply with one short sentence.'); t.send(); wait(n+': answers',lambda:done(1),40); t.say.insert(0,'What is my name?'); t.send(); wait(n+': remembers the talk',lambda:done(2) and 'Sam' in text().split('What is my name?')[1],40)
    said[n]=[x for x in text().split('\n') if x.startswith('Model:')]; print('    ',said[n],[x for x in text().split('\n') if 'a second)' in x]); p=t.chat
    if card and w=='--cpu': t.toggle(); p.wait(10)
if card: same=said['processor']==said['graphics card'] and len(said['processor'])==2; print('PASS' if same else 'FAIL','both engines gave the same answers'); bad.extend([] if same else ['same answers'])
r.destroy(); p.wait(10); print('PASS chat program closed with the window'); print('RESULT',bad or 'ok')
