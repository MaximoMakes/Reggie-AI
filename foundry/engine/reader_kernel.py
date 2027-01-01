"""Validated native Reader ABI. NumPy remains available if AVX2, FMA or the library is absent."""
import os,ctypes
from pathlib import Path
from functools import lru_cache
import numpy as np
from core import check
@lru_cache(None)
def load():
    try:
        try:from numpy._core._multiarray_umath import __cpu_features__ as flags
        except ImportError:from numpy.core._multiarray_umath import __cpu_features__ as flags
        if not flags.get('AVX2') or not flags.get('FMA3'):return None
        lib=ctypes.CDLL(str(Path(__file__).with_name('reggie_reader.dll' if os.name=='nt' else 'libreggie_reader.so')))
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
