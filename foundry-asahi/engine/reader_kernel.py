"""Validated native Reader ABI. The runner falls back to PyTorch when the native library is unavailable."""
import os,ctypes
from pathlib import Path
from functools import lru_cache
import numpy as np
from core import check
@lru_cache(None)
def load():
    import native_cpu
    try:
        lib=native_cpu.library('reader')
        fn=lib.reggie_reader_v1
        fn.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*6
        fn.restype=ctypes.c_int
        return fn
    except (ImportError,AttributeError,OSError):return None

def bind(weights,h):
    if os.getenv('REGGIE_PORTABLE')=='1':return None
    fn=load()
    if not fn:return None
    keys=['emb.weight','dec.weight_ih_l0','dec.weight_hh_l0','dec.bias_ih_l0','dec.bias_hh_l0']
    blocks=[f'{b}.{layer}' for b in ('local','fuse','lines') for layer in (0,2,3)]
    for k in blocks+['question','query','seed','key','vocab']:keys.extend([k+'.weight',k+'.bias'])
    check(len(keys)==33 and set(weights)==set(keys),'Incompatible Reader ABI')
    pointers=(ctypes.c_void_p*len(keys))(*(weights[k].ctypes.data for k in keys))
    def predict(r,limit,linked):
        n=len(r['ids'])
        ids=np.ascontiguousarray(r['ids'],dtype='i4')
        loc=np.ascontiguousarray(r['lines'],dtype='i4')
        feat=np.ascontiguousarray(r['features'],dtype='f4')
        links=np.ascontiguousarray(r['links'],dtype='f4')
        check(1<=n<=192 and ids.shape==loc.shape==(n,) and feat.shape==(n,14) and links.shape==(n,10),'Invalid Reader features')
        result=np.empty(12,dtype='i4')
        count=fn(h,len(weights['emb.weight']),n,min(12,limit),int(linked),pointers,
                 ids.ctypes.data,loc.ctypes.data,feat.ctypes.data,links.ctypes.data,result.ctypes.data)
        check(0<count<=12,'Native Reader could not decode this prompt')
        return result[:count].tolist()
    return predict
