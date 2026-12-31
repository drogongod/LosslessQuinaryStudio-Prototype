# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""The small format: made-up tables of every kind against plain big-number sums, plus speed. Needs only the engine."""
import _here
import sys,time,ctypes as C,numpy as np,egypt_model as E
class Small(C.Structure): _fields_=[('data',C.c_void_p)]+[(n,C.c_int32) for n in 'M K S G digits planes wide low'.split()]+[('card',C.c_void_p)]
p=lambda a:a.ctypes.data_as(C.c_void_p); R=np.random.default_rng(1); L=E.L
card=None
if '--card' in sys.argv:
    card=C.CDLL(E.HERE+'/egypt_card'+E.EXT); card.card_small_load.restype=C.c_void_p; assert not card.card_open(C.c_int64(1024),128,C.c_int64(2**30),C.c_int64(2**28)); assert not card.card_small_open(260,C.c_int64(20000)); f=lambda n:C.cast(getattr(card,n),C.c_void_p); L.small_card(f('card_small_in'),f('card_small_ups'),f('card_small_begin'),f('card_small_end'))
def make(M,K,dg,pl,low=-20):
    wide=96 if dg==3 else 64; G=-(-K//wide); S=-(-M//32); h=dg**pl//2; w=R.integers(-h,h+1,(M,K),dtype=np.int8); sc=R.integers(0,256,(M,G),dtype=np.uint8)
    d=np.zeros(S*G*(32+640*pl)+64,np.uint8); L.small_pack(p(w),p(sc),M,K,dg,pl,p(d)); return w,sc,d,Small(d.ctypes.data,M,K,S,G,dg,pl,wide,low)
for dg,pl in [(3,1),(5,1),(3,2),(5,2)]:
    for M,K in [(70,200),(256,3840)]:
        w,sc,d,m=make(M,K,dg,pl); W=np.zeros((M,m.G*m.wide),np.int64); W[:,:K]=w; s=(16+(sc&15)).astype(np.int64)<<(sc>>4)
        for top in (1023,16255):
            x=np.zeros(m.G*m.wide,np.int16); x[:K]=R.integers(-top,top+1,K); y=np.zeros(M,np.int64); e=-8; L.small_run(C.byref(m),p(x),e,p(y),4)
            g=x.reshape(m.G,m.wide).astype(np.int64); up=np.array([max(0,int(np.bitwise_or.reduce(np.abs(a))).bit_length()-10) for a in g]); q=np.stack([np.clip((a+(1<<u>>1))>>u,-1023,1023) if u else a for a,u in zip(g,up)])
            t=(np.einsum('mgw,gw->mg',W.reshape(M,m.G,m.wide),q)*s<<up).sum(1); sh=-(m.low-4+e+32); t=t<<-sh if sh<=0 else (t+(1<<(sh-1)))>>sh
            assert (t==y).all(),('wrong total',dg,pl,M,K,top)
        o=np.zeros(m.G*m.wide+8,np.int64)
        for r in (0,17,M-1): L.small_row(C.byref(m),r,p(o)); assert (o[:K]==(W[r].reshape(m.G,m.wide)*s[r][:,None]).reshape(-1)[:K]).all(),'wrong row'
    if card:
        for M,K in [(70,200),(15360,3840),(3840,15360)]:
            w,sc,d,m=make(M,K,dg,pl); x=np.zeros(m.G*m.wide,np.int16); x[:K]=R.integers(-9000,9001,K); y=np.zeros(M,np.int64); z=y.copy(); L.small_run(C.byref(m),p(x),-8,p(y),8)
            m.card=card.card_small_load(C.byref(m)); assert m.card,'no room'; L.small_run(C.byref(m),p(x),-8,p(z),8); assert (y==z).all(),('the card differs',dg,pl,M,K,int((y!=z).sum()))
            t=time.time()
            for _ in range(200): L.small_run(C.byref(m),p(x),-8,p(z),8)
            t=(time.time()-t)/200; print(f'   card {M}x{K}: same totals; {t*1e6:.0f} us, {M*K/t/1e9:.0f} billion weights a second, {d.nbytes/t/1e9:.0f} GB/s')
    print('PASS',{1:'one',2:'two'}[pl],{3:'ternary',5:'base-5'}[dg],'digit(s) a weight: totals and rows',flush=True)
    if '--speed' in sys.argv:
        w,sc,d,m=make(15360,3840,dg,pl); x=R.integers(-1000,1001,3840).astype(np.int16); y=np.zeros(15360,np.int64)
        for th in (8,16,24):
            t=time.time(); n=0
            while time.time()-t<.6: L.small_run(C.byref(m),p(x),-8,p(y),th); n+=1
            t=(time.time()-t)/n; print(f'   {d.nbytes*8/w.size:.2f} bits, {th} threads: {d.nbytes/t/1e9:.1f} GB/s, {w.size/t/1e9:.0f} billion weights a second')
