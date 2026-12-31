# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Opens only the Egyptian tab, refuses a bad convert, loads a converted model and holds a two-message chat. Usage: test_tab.py CONVERTED_FOLDER"""
import sys,time,tkinter as tk,studio_tab as T
r=tk.Tk(); r.geometry('900x620'); f=tk.Frame(r); f.pack(fill=tk.BOTH,expand=True); t=T.EgyptTab(f); text=lambda:t.log.get('1.0',tk.END); bad=[]
def wait(name,f,s):
    e=time.time()+s
    while time.time()<e and not f(): r.update(); time.sleep(.02)
    ok=bool(f()); print('PASS' if ok else 'FAIL',name,flush=True); bad.extend([] if ok else [name])
done=lambda n:text().count('a second)')>=n and str(t.btn['state'])=='normal'
t.src.set(sys.argv[1]); t.dst.set(sys.argv[1]); t.convert(); wait('refuses to write into a folder that is not empty',lambda:'not empty' in text() and not t.job,20)
t.model.set(sys.argv[1]); t.toggle(); wait('loads the base-5 file',lambda:str(t.btn['state'])=='normal',40)
t.say.insert(0,'My name is Sam. Reply with one short sentence.'); t.send(); wait('answers',lambda:done(1),40); t.say.insert(0,'What is my name?'); t.send(); wait('remembers the talk',lambda:done(2) and 'Sam' in text().split('What is my name?')[1],40)
p=t.chat; r.destroy(); p.wait(10); print('PASS chat program closed with the window'); print('RESULT',bad or 'ok')
