"""Inference-only FG3 decoding. Per-request KV buffers and optional packed CPU projections."""
from pathlib import Path
from functools import lru_cache
import ctypes,os,sys,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import reggie,rt2
from network import ReggieV4Torch

@lru_cache(None)
def native():
    if os.getenv('REGGIE_PORTABLE')=='1':return None
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        try:from numpy.core._multiarray_umath import __cpu_features__ as features
        except ImportError:return None
    if not features.get('AVX2') or not features.get('FMA3'):return None
    try:
        name='reggie_packed.dll' if os.name=='nt' else 'libreggie_packed.so'
        func=ctypes.CDLL(str(Path(__file__).with_name(name))).rt3_linear
        func.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_size_t]
        func.restype=ctypes.c_int
        return func
    except (OSError,AttributeError):return None

class PackedLinear(nn.Module):
    def __init__(self,data,shape,bits,bias):
        super().__init__()
        self.rows,self.cols=shape
        self.codes=np.frombuffer(data,np.uint8)
        self.bits=bits
        self.register_buffer('bias',bias.float().cpu().contiguous())
        if list(self.bias.shape)!=[self.rows] or not native():raise ValueError('Invalid packed backend')
    def forward(self,x):
        if x.shape[-1]!=self.cols or x.device.type!='cpu' or x.dtype!=torch.float32:raise ValueError('Packed CPU input mismatch')
        x=x.contiguous()
        out=torch.empty((*x.shape[:-1],self.rows),dtype=x.dtype,device='cpu')
        code=native()(x.data_ptr(),self.codes.ctypes.data,self.bias.data_ptr(),out.data_ptr(),
            x.numel()//self.cols,self.rows,self.cols,self.bits,self.codes.nbytes)
        if code:raise ValueError('Packed matrix layout mismatch')
        return out

def load(reader,device,packed=True):
    cfg=reggie.contract(reader.metadata);reggie.check_fg3(cfg,reader.index)
    if cfg['context']>8192:raise ValueError('FG3 context exceeds the runner limit')
    with torch.device('meta'):
        m=ReggieV4Torch(2048,cfg['width'],cfg['layers'],cfg['heads'],cfg['ff'],cfg['context'],0.)
    use=packed and device=='cpu' and native() is not None
    m.mapped_linear=0
    for name,layer in list(m.named_modules()):
        if not name:continue
        if isinstance(layer,nn.Linear):
            key=name+'.weight';r=reader.index[key]
            if use and r['codec'] in rt2.QUANT:
                # Check ranges and scales in one matrix at a time before native access.
                reader[key]
                raw=memoryview(reader._map)[reader.base+r['offset']:reader.base+r['offset']+r['size']]
                bias=torch.from_numpy(reader[name+'.bias'].copy())
                scope,part=name.rsplit('.',1)
                mod=PackedLinear(raw,r['shape'],int(r['codec'][1]),bias)
                setattr(m.get_submodule(scope),part,mod)
                m.mapped_linear+=1
                continue
        for attr,_ in list(layer.named_parameters(recurse=False)):
            tensor=torch.from_numpy(reader[name+'.'+attr].copy()).to(device=device,dtype=torch.float32)
            setattr(layer,attr,nn.Parameter(tensor,requires_grad=False))
    if any(t.device.type=='meta' for t in m.parameters()):raise ValueError('Missing parameter')
    return m.eval()

class KV:
    """Exact causal prefill followed by one-token steps with learned position offsets."""
    def __init__(self,model,capacity):
        self.m=model;self.pos=0;self.capacity=capacity
        if not 0<capacity<=model.wpe.num_embeddings:raise ValueError('Invalid cache size')
        self.layers=[]
    @torch.inference_mode()
    def advance(self,ids):
        m=self.m
        n=len(ids);end=self.pos+n
        if not n or end>self.capacity or (self.pos and n>1):raise ValueError('Invalid cache update')
        device=m.wte.weight.device
        ix=torch.as_tensor([ids],device=device,dtype=torch.long)
        h=m.wte(ix)+m.wpe.weight[self.pos:end]
        for layer,block in enumerate(m.blocks):
            att=block.attn;d=att.head_dim
            q,k,v=(t.transpose(1,2) for t in att.wqkv(block.ln1(h)).view(1,n,3,att.n_heads,d).unbind(2))
            if not self.pos:
                self.layers.append((k.new_empty(1,att.n_heads,self.capacity,d),v.new_empty(1,att.n_heads,self.capacity,d)))
            keys,values=self.layers[layer]
            keys[:,:,self.pos:end].copy_(k);values[:,:,self.pos:end].copy_(v)
            # A one-token query sees every previous key, including the new token.
            y=F.scaled_dot_product_attention(q,keys[:,:,:end],values[:,:,:end],is_causal=(n>1))
            h=h+att.wo(y.transpose(1,2).contiguous().view(1,n,-1))
            h=h+block.w2(F.gelu(block.w1(block.ln2(h)),approximate='tanh'))
        self.pos=end
        return F.linear(m.lnf(h[:,-1]),m.wte.weight)[0]/(m.wte.embedding_dim//256)


class Replay:
    """One fixed CUDA graph per loaded FG3, shared only under the runner lock."""
    def __init__(self,m):
        self.m=m
        self.length=m.wpe.num_embeddings
        self.token=torch.zeros((1,1),device='cuda',dtype=torch.long)
        self.at=torch.zeros(1,device='cuda',dtype=torch.long)
        self.positions=torch.arange(self.length,device='cuda')
        self.layers=[tuple(torch.zeros((1,b.attn.n_heads,self.length,b.attn.head_dim),device='cuda') for _ in range(2)) for b in m.blocks]
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self._one()
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):self.result=self._one()
    def _one(self):
        m=self.m
        h=m.wte(self.token)+m.wpe(self.at)
        visible=(self.positions<=self.at).view(1,1,1,-1)
        for (keys,values),b in zip(self.layers,m.blocks):
            a=b.attn
            q,k,v=(z.transpose(1,2) for z in a.wqkv(b.ln1(h)).view(1,1,3,a.n_heads,a.head_dim).unbind(2))
            keys.index_copy_(2,self.at,k);values.index_copy_(2,self.at,v)
            y=F.scaled_dot_product_attention(q,keys,values,attn_mask=visible)
            h=h+a.wo(y.transpose(1,2).reshape(1,1,-1))
            h=h+b.w2(F.gelu(b.w1(b.ln2(h)),approximate='tanh'))
        return F.linear(m.lnf(h[:,0]),m.wte.weight)[0]/(m.wte.embedding_dim//256)
    @torch.inference_mode()
    def reset(self,ids):
        pref=KV(self.m,len(ids))
        logits=pref.advance(ids)
        for dst,src in zip(self.layers,pref.layers):
            for full,part in zip(dst,src):
                full[:,:,:len(ids)].copy_(part)
                full[:,:,len(ids):].zero_()
        self.pos=len(ids)
        return logits
    @torch.inference_mode()
    def step(self,token):
        if self.pos>=self.length:raise ValueError('Context exhausted')
        self.at.fill_(self.pos);self.token.fill_(token);self.pos+=1
        self.graph.replay()
        return self.result

