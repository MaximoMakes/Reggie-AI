"""Independent CPU generation for compatible FG2/FG3 checkpoints."""
import json, os, sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
def softmax(x):
    ex=np.exp(x-x.max(axis=-1,keepdims=True))
    return ex/ex.sum(axis=-1,keepdims=True)
def gelu(h):
    return .5*h*(1+np.tanh(np.float32(.7978845608028654)*(h+.044715*h*h*h)))
def continuation(p,tok,prompts,limit,trace=None):
    width=p['wte.weight'].shape[-1]
    heads=width//32
    def proj(x,k):return x@p[k+'.weight'].T+p[k+'.bias']
    def norm(x,k):
        v=x-x.mean(axis=-1,keepdims=True)
        return v/np.sqrt((v*v).mean(axis=-1,keepdims=True)+1e-5)*p[k+'.weight']+p[k+'.bias']
    inputs=[tok.encode(s,True,False) for s in prompts]
    lens=np.array([len(x) for x in inputs])
    max_ctx=int(max(lens))+limit
    if max_ctx>p['wpe.weight'].shape[0]:raise ValueError('prompt exceeds context, no truncation')
    kcache=np.zeros((16,len(lens),heads,max_ctx,32),np.float32)
    vcache=np.zeros_like(kcache)
    arr=np.zeros((len(lens),max_ctx),np.int32)
    for i,ids in enumerate(inputs):arr[i,:len(ids)]=ids
    for i in range(max_ctx-1):
        x=p['wte.weight'][arr[:,i]]+p['wpe.weight'][i]
        for layer in range(16):
            b=f'blocks.{layer}'
            a=b+'.attn'
            q,k,v=proj(norm(x,b+'.ln1'),a+'.wqkv').reshape(len(lens),3,heads,32).transpose(1,0,2,3)
            kcache[layer,:,:,i,:]=k
            vcache[layer,:,:,i,:]=v
            ks=kcache[layer,:,:,:i+1,:]
            vs=vcache[layer,:,:,:i+1,:]
            weights=softmax(np.matmul(q[:,:,None,:],ks.swapaxes(-2,-1))*np.float32(32**-.5))
            x=x+proj((weights@vs).reshape(len(lens),width),a+'.wo')
            x=x+proj(gelu(proj(norm(x,b+'.ln2'),b+'.w1')),b+'.w2')
        if trace is not None:
            trace.append(((norm(x,'lnf')@p['wte.weight'].T)/(width//256))[lens>i].copy())
        valid=lens<=i+1
        if valid.any():
            z=(norm(x[valid],'lnf')@p['wte.weight'].T)/(width//256)
            z[:,:2]=-np.inf
            arr[valid,i+1]=z.argmax(-1)
    for i,begin in enumerate(lens):
        out=arr[i,begin:begin+limit].tolist()
        eos=2 in out
        if eos:out=out[:out.index(2)]
        text=tok.decode(out)[0]
        yield dict(reply=text,stopped=eos,generated_tokens=len(out),input_tokens=int(begin),stop_reason='eos' if eos else 'token_cap')
