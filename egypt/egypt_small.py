# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Writes a model in the small format (egypt_small.c): one or two ternary or base-5 digits for each weight."""
import json,hashlib,numpy as np,egypt_model as E
SPLIT={3:(3,1),9:(3,2),5:(5,1),25:(5,2)}                         # levels -> digits, how many
def pack(k,scale,levels):
    """k: whole-number weights, scale: one number per row and group. -> bytes of the table, and how to read them"""
    digits,planes=SPLIT[levels]; wide=96 if digits==3 else 64; M,n=k.shape; G=-(-n//wide); assert scale.shape==(M,G),(scale.shape,(M,G))
    m,e=np.frexp(scale.astype(np.float64)); m=np.rint(m*32).astype(np.int64); e=e-1; m,e=np.where(m>31,16,m),np.where(m>31,e+1,e)     # scale = m/16 x 2^e, m 16..31
    low=int(e.max())-15; small=e<low; m=np.where(small,16,m); e=np.maximum(e,low); b=((e-low)<<4|(m-16)).astype(np.uint8)
    d=np.zeros((-(-M//32))*G*(32+640*planes),np.uint8); k=np.ascontiguousarray(k); b=np.ascontiguousarray(b); p=lambda a:E.P(E.p(a)); E.L.small_pack(p(k),p(b),M,n,digits,planes,p(d)); return d,[digits,planes,wide,low]
def write(half,D,T,N,names,tables):
    """half: the unfinished file. D, T, N, names: from egypt_model.examine. tables: yields name, whole-number weights, scales, levels."""
    left=set(T)
    if 'lm_head.weight' in left and twice(names,T): left.remove('lm_head.weight')
    parts={}; shapes={}; sha={}; small={}; at=0; room=(4096+1100*len(names)+63)//64*64-8
    with open(half,'wb') as f:
        f.write(bytes(8+room))                                                   # the list of parts goes here at the end
        def put(n,v):
            nonlocal at; v=np.ascontiguousarray(v); parts[n]=[v.dtype.str,list(v.shape),at]; sha[n]=hashlib.sha256(v).hexdigest(); f.write(memoryview(v).cast('B')); f.write(bytes(-v.nbytes%64)); at+=(v.nbytes+63)//64*64
        for n,k,s,lv in tables:
            assert n in left and list(k.shape)==list(names[n][1]),n; left.remove(n); d,how=pack(k,s,lv); small[n]=how; shapes[n]=[*k.shape,0]; put(n+'|small',d)
        assert not left,('missing',sorted(left)[:3])
        for n in N: _,size,raw=names[n]; shapes[n]=list(size); put(n+'|raw',np.ascontiguousarray(raw).view(np.uint16).reshape(size))
        h=json.dumps(dict(kind=E.SMALL,bytes=at,same={},shapes=shapes,small=small,sha256=sha,not_run=[n for n in names if n not in set(T+N)],parts=parts)).encode(); assert len(h)<=room
        f.seek(0); f.write(room.to_bytes(8,'little')+h.ljust(room))
def twice(names,T):
    """Some models store the word table a second time as the output table. Once is enough."""
    a,b=names[T[0]],names['lm_head.weight']; return list(a[1])==list(b[1]) and np.array_equal(a[2],b[2])
