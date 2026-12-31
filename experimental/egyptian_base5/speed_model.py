# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE at the repository root).
"""Whole-model speed. Usage: speed_model.py FOLDER THREADS [seconds]. Prints the speed in each slice of time, to show slowdowns."""
import sys,time,egypt_model as E
m=E.Egypt(sys.argv[1],maxlen=64,threads=int(sys.argv[2])); end=time.time()+float(sys.argv[3] if len(sys.argv)>3 else 12); t=[]; m.step(5)
while time.time()<end:
    if m.m.pos>=16: m.reset()
    a=time.perf_counter(); m.step(100); t.append(time.perf_counter()-a)
k=max(1,len(t)//5); print(f'{sys.argv[2]} threads: best {1/min(t):.2f}; over time',' '.join(f'{len(t[i:i+k])/sum(t[i:i+k]):.2f}' for i in range(0,len(t),k)),'word-pieces/s',flush=True)
