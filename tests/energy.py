# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Energy meter for Windows: processor package (Intel/AMD's own counter, as Windows reports it) and NVIDIA card (its own counter)."""
import ctypes as C,time,threading
class Meter:
    """with Meter() as m: work ...   then m.cpu and m.card in joules, m.time in seconds. Samples power 10 times a second."""
    def __init__(s):
        s.pdh=C.WinDLL('pdh'); s.q=C.c_void_p(); s.c=C.c_void_p(); s.pdh.PdhOpenQueryW(None,None,C.byref(s.q)); s.pdh.PdhAddEnglishCounterW.argtypes=[C.c_void_p,C.c_wchar_p,C.c_void_p,C.c_void_p]
        e=s.pdh.PdhAddEnglishCounterW(s.q,r'\Energy Meter(RAPL_Package0_PKG)\Power',None,C.byref(s.c)); assert e==0,('no processor meter',hex(e&0xffffffff))
        s.nv=C.WinDLL('nvml'); assert s.nv.nvmlInit_v2()==0; s.d=C.c_void_p(); s.nv.nvmlDeviceGetHandleByIndex_v2(0,C.byref(s.d))
    def watts(s):
        class V(C.Structure): _fields_=[('s',C.c_ulong),('v',C.c_double)]
        v=V(); s.pdh.PdhCollectQueryData(s.q); e=s.pdh.PdhGetFormattedCounterValue(s.c,0x200,None,C.byref(v)); mw=C.c_uint(); s.nv.nvmlDeviceGetPowerUsage(s.d,C.byref(mw)); return (v.v/1000 if e==0 else None),mw.value/1000
    def __enter__(s): s.watts(); s.rows=[]; s.stop=False; s.t=threading.Thread(target=s.loop); s.t0=time.time(); s.t.start(); return s
    def loop(s):
        while not s.stop: time.sleep(.1); s.rows.append((time.time(),)+s.watts())
    def __exit__(s,*a):
        s.time=time.time()-s.t0; s.stop=True; s.t.join(); c=[r[1] for r in s.rows if r[1]]; g=[r[2] for r in s.rows]; s.cpu_w=sum(c)/max(1,len(c)); s.card_w=sum(g)/max(1,len(g)); s.cpu=s.cpu_w*s.time; s.card=s.card_w*s.time
if __name__=='__main__':
    for _ in range(2):
        with Meter() as m: time.sleep(4)
        print(f'processor {m.cpu_w:.1f} W, card {m.card_w:.1f} W, {len(m.rows)} samples, distinct {len(set(r[1] for r in m.rows))}')
