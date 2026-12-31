# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Speed at different points of a conversation. Usage: test_speed.py CONVERTED_FOLDER [--card] [threads ...]
Later words are slower because each new word looks back at all earlier ones. The clock is moved straight to each point; best of 3 runs of 6."""
import _here
import sys,time,egypt_model as E
a=[x for x in sys.argv[1:] if not x.startswith('--')]; m=E.Egypt(a[0],maxlen=2048,threads=E.THREADS,card='--card' in sys.argv); print(m.where()); m.step(5)
for th in [int(x) for x in a[1:]] or [m.m.threads]:
    m.m.threads=th; o=[]
    for at in (20,250,500,1000,2000):
        b=[]
        for _ in range(3):
            m.m.pos=at; t=time.perf_counter()
            for _ in range(6): m.next(100)
            b.append(6/(time.perf_counter()-t))
        o.append(f'at word {at}: {max(b):.1f}')
    print(f'{th} threads   '+'   '.join(o)+'   word-pieces/s',flush=True)
m.close()
