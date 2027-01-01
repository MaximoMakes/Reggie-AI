"""FG4-copy-1 deployment in Foundry. No trainer imports and no arbitrary Python checkpoint loads."""
import codecs, math, re, os
from pathlib import Path
from contextlib import nullcontext
from filelock import FileLock,Timeout
import core as c
import reggie
import numpy as np

MODEL_DIR=c.ROOT.parent/'models'
FG4_WORK=c.ROOT.parent/'FG4'/'work'
from fg4_profiles import LEGACY,FAMILY,identify
META=LEGACY.metadata()
PARAMETERS=LEGACY.parameters
def layouts():return LEGACY.layouts()

def validate(reader,verify=True):
    c.check(isinstance(reader,reggie.Reader),'FG4 requires a ReggieTensor 3 container')
    h=reader.metadata
    profile=identify(h)
    c.check(reader.tokenizer==c.read(c.VOCAB),'FG4 tokenizer differs from this release')
    c.check(type(h.get('step'))==int and h['step']>=0,'Invalid FG4 training step')
    c.check(isinstance(h.get('snapshot'),str) and re.fullmatch('[0-9a-f]{64}',h['snapshot']),'Missing FG4 snapshot digest')
    c.check(h.get('chat_context','direct') in ('direct','visible-v1'),'Unknown FG4 chat context mode')
    kind=h.get('precision')
    c.check(kind in ('f32','f16','q8g32','q4g32','hybrid4'),'Unknown FG4 precision')
    shapes=profile.layouts()
    c.check(set(shapes)==set(reader.index),'Unknown or missing FG4 tensors')
    for name,shape in shapes.items():
        t=reader.index[name]
        codec='f32' if len(shape)==1 else kind
        if codec=='hybrid4':codec='q4g32' if name.startswith('blocks.') else 'q8g32'
        c.check(t['shape']==shape and t['codec']==codec,'Invalid shape or codec for '+name)
        if verify:c.check(np.isfinite(reader[name]).all(),'Nonfinite FG4 values in '+name)
    c.check(sum(math.prod(x) for x in shapes.values())==profile.parameters,'FG4 parameter count')
    return h

def catalog():
    result=[]
    path=MODEL_DIR/'index.json'
    if not path.is_file():return result
    idx=c.read(path)
    for item in idx['models']:
        name=item['filename'];pin=item['sha256']
        c.check(isinstance(name,str) and re.fullmatch('[A-Za-z0-9_.-]{1,150}[.]reggie',name),'Invalid FG4 registry entry')
        c.check(re.fullmatch('[a-f0-9]{64}',pin),'Invalid registered digest')
        file=MODEL_DIR/name
        if not file.is_file():continue
        c.check(file.resolve().parent==MODEL_DIR.resolve(),'Invalid registered FG4 path')
        key='fg4-'+pin[:24]
        profile=FAMILY.get(item.get('tier')) if 'tier' in item else LEGACY
        c.check(profile is not None and item.get('variant',LEGACY.variant)==profile.variant and
                item.get('parameters',profile.parameters)==profile.parameters,'Invalid registered model dimensions.')
        result.append(dict(id=key,name=item['name'],kind='FG4',architecture=profile.variant,sha256=pin,bytes=file.stat().st_size,
                           tier=profile.key,parameters=profile.parameters,step=item['step'],precision=item['precision'],
                           preferred=key==idx.get('preferred'),source=profile.name,filename=name))
    return result

def resolve(key):
    for entry in catalog():
        if entry['id']==key:
            path=MODEL_DIR/entry['filename']
            c.check(c.digest(path)==entry['sha256'],'Registered FG4 file changed')
            return path
    raise ValueError('This FG4 export is unavailable. Select an installed model.')

def occupied():
    if not FG4_WORK.is_dir():return False
    try:
        with FileLock(str(FG4_WORK/'train.lock'),timeout=0):return False
    except Timeout:return True

def compress(src,dst,mode):
    """Encode one tensor at a time, pin the immediate parent and never replace a destination."""
    import shutil
    src=Path(src);dst=Path(dst)
    c.check(not dst.exists() and dst.suffix.lower()=='.reggie','Choose an unused .reggie path')
    c.check(mode in ('q4g32','q8g32','hybrid4','native'),'FG4 supports Q4, Q8, hybrid4 or native')
    r=reggie.open_model(src)
    meta=dict(validate(r,False))
    if mode=='native':return reggie.convert(src,dst,mode)
    c.check(meta['precision'] in ('f32','f16'),'Use a full precision or FP16 source to avoid compounding compression error')
    c.check(shutil.disk_usage(dst.parent).free>1500*1024**2,'Check local disk space for the new export')
    meta['precision']=mode
    def stream_weights():
        for name,t in r.index.items():
            matrix=len(t['shape'])==2
            codec=mode if matrix else 'f32'
            if codec=='hybrid4':codec='q4g32' if name.startswith('blocks.') else 'q8g32'
            arr=r[name].astype(np.float32,copy=False)
            c.check(np.isfinite(arr).all(),'Nonfinite weights '+name)
            yield name,t['shape'],codec,reggie.rt2.pack(arr,codec)
    reggie.emit(dst,meta,r.tokenizer,stream_weights(),dict(mode=mode,parent_sha256=c.digest(src)))

def load(reader,device,default_kernel='dense'):
    import torch
    from torch import nn
    import network
    h=validate(reader,False)
    width=h['width']
    with torch.device('meta'):
        m=network.ReggieV4Torch(2048,width,h['depth'],h['heads'],h['ff'],1024,0.)
        m.read_q=nn.Linear(width,192)
        m.read_k=nn.Linear(width,192)
        m.read_prev=nn.Linear(width,192,bias=False)
        m.gate=nn.Linear(width,1)
    c.check(set(m.state_dict())==set(reader.index),'Unrecognized tensor layout')
    from fast_decode import native,PackedLinear
    backend=os.getenv('REGGIE_FG4_CPU',default_kernel) if device=='cpu' else 'dense'
    c.check(backend in ('dense','packed','dynamic'),'Unknown FG4 CPU kernel')
    packed=backend=='packed' and native() is not None
    m.mapped_linear=0
    for name,layer in list(m.named_modules()):
        if not name:continue
        if packed and name.startswith('blocks.') and isinstance(layer,nn.Linear):
            key=name+'.weight'
            entry=reader.index[key]
            if entry['codec'] in ('q8g32','q4g32'):
                c.check(np.isfinite(reader[key]).all(),'Nonfinite weights '+key)
                data=memoryview(reader._map)
                start=reader.base+entry['offset']
                bias=reader[name+'.bias']
                c.check(np.isfinite(bias).all(),'Nonfinite bias '+name)
                mapped=PackedLinear(data[start:start+entry['size']],entry['shape'],int(entry['codec'][1]),torch.from_numpy(bias.copy()))
                scope,attr=name.rsplit('.',1)
                setattr(m.get_submodule(scope),attr,mapped)
                m.mapped_linear+=1
                continue
        for attr,p in list(layer.named_parameters(recurse=False)):
            key=name+'.'+attr
            data=reader[key]
            c.check(np.isfinite(data).all(),'Nonfinite weights '+key)
            param=torch.from_numpy(data.copy()).to(device=device,dtype=torch.float32)
            setattr(layer,attr,nn.Parameter(param,requires_grad=False))
    c.check(not any(p.device.type=='meta' for p in m.parameters()),'Missing model tensors')
    if backend=='dynamic':
        torch.ao.quantization.quantize_dynamic(m.blocks,{nn.Linear},dtype=torch.qint8,inplace=True)
    m.requires_grad_(False)
    m.export_info={k:h[k] for k in ('step','precision','snapshot','variant')}
    if 'tier' in h:m.export_info.update(tier=h['tier'],parameters=h['parameters'])
    m.export_info.update(kernel='dynamic' if backend=='dynamic' else ('packed' if m.mapped_linear else 'dense'),
                         packed_projections=m.mapped_linear,chat_context=h.get('chat_context','direct'))
    return m.eval()

def visible_limit(ids):
    """Only the retained dialogue before the answer delimiter is a copy source."""
    marker=b'\nReggie:'
    # The normal BPE ends with the same sequence of delimiter tokens. If the
    # last content token straddles that boundary, exclude that whole token.
    suffix=c.TOK.encode(marker.decode(),False,False)
    if ids[-len(suffix):]==suffix:return len(ids)-len(suffix)
    tail=b'';i=len(ids)
    while i>1 and len(tail)<len(marker):
        i-=1
        tail=c.TOK.token_bytes(ids[i])+tail
    c.check(tail.endswith(marker) and i>1,'Missing assistant delimiter')
    return i

def prepare(msgs,a,make_prefix,visible=False):
    limit=a.get('max_tokens',96)
    notes=a.get('fg4_notes','')
    c.check(isinstance(notes,str) and len(notes)<=16000,'Invalid notes')
    notes=notes.strip()
    if visible:
        c.check(not notes and len(msgs)%2==1 and all(m['role']==('user' if i%2==0 else 'assistant') for i,m in enumerate(msgs)),
                'Use only conversation messages.')
    if not notes:
        ids,dropped=make_prefix(msgs,1024-limit)
        return ids,visible_limit(ids) if visible else 0,dropped
    question=msgs[-1]['content']
    if question.startswith(notes+'\n'):question=question[len(notes)+1:]
    c.check(question.strip(),'Include a question with your notes')
    ids=c.TOK.encode('User: '+notes+'\n'+question+'\nReggie:',True,False)
    c.check(len(ids)+limit<=1024,'The notes, question and output limit exceed 1,024 tokens. Use shorter notes or reduce the limit.')
    cut=len(c.TOK.encode('User: '+notes,True,False))
    return ids,cut,len(msgs)-1

class Cache:
    """Single-request immutable prefill keys and bounded per-layer KV memory."""
    def __init__(self,model,ids,capacity,cut,device):
        import torch
        self.torch=torch
        self.m=model
        self.limit=capacity
        self.device=device
        self.kv=[]
        self.cut=cut
        self.ids=torch.as_tensor([ids],device=device,dtype=torch.long)
        self.pos=torch.arange(capacity,device=device)
        self.length=0
    def advance(self,token=None):
        torch=self.torch
        F=torch.nn.functional
        m=self.m
        ids=self.ids if token is None else torch.as_tensor([[token]],device=self.device)
        assert (token is None)==(self.length==0)
        end=self.length+ids.size(1)
        c.check(end<=self.limit,'Request exceeded KV buffer')
        h=m.wte(ids)+m.wpe(self.pos[self.length:end])
        width=h.size(2)
        heads=width//32
        for i,block in enumerate(m.blocks):
            q,k,v=block.attn.wqkv(block.ln1(h)).view(1,-1,3,heads,32).unbind(2)
            if not self.length:
                keys=k.new_empty((1,self.limit,heads,32));vals=torch.empty_like(keys)
                self.kv.append((keys,vals))
            else:keys,vals=self.kv[i]
            keys[:,self.length:end]=k;vals[:,self.length:end]=v
            a=F.scaled_dot_product_attention(q.transpose(1,2),keys[:,:end].transpose(1,2),vals[:,:end].transpose(1,2),is_causal=not self.length)
            h=h+block.attn.wo(a.transpose(1,2).contiguous().view(1,-1,width))
            h=h+block.w2(F.gelu(block.w1(block.ln2(h)),approximate='tanh'))
        h=m.lnf(h)
        if not self.length and self.cut:
            # Retain prefill shape and mask all positions after the permitted source.
            self.keys=m.read_k(h)+F.pad(m.read_prev(h[:,:-1]),(0,0,1,0))
        self.length=end
        last=h[:,-1:]
        p=(F.linear(last[:,0],m.wte.weight).float()*.25).softmax(-1)
        if self.cut:
            a=(m.read_q(last)@self.keys.transpose(1,2)).squeeze(1).float()*192**-.5
            a[:,self.cut:]=-torch.inf
            gate=m.gate(last[:,0]).float().sigmoid()
            p=p*(1-gate)
            p.scatter_add_(1,self.ids,a.softmax(-1)*gate)
        c.check(bool(torch.isfinite(p).all()),'Nonfinite FG4 probabilities')
        return p[0]

def stream(engine,msgs,a,meta,stop,make_prefix,conversation=False):
    import torch
    m=engine.net;device=engine.device
    visible=conversation and m.export_info.get('chat_context')=='visible-v1'
    ids,cut,dropped=prepare(msgs,a,make_prefix,visible)
    limit=a.get('max_tokens',96);temp=a.get('temperature',0)
    meta.update(prompt_tokens=len(ids),dropped_messages=dropped,network='FG4',source_copy=bool(cut) and not visible,visible_copy=bool(visible),
                context_capacity=1024,**m.export_info)
    if dropped:meta['warning']=f'{dropped} older messages omitted. '+('Attached notes take precedence.' if meta['source_copy'] else 'Context limit reached.')
    rng=torch.Generator(device=device).manual_seed(a.get('seed',631))
    decoder=codecs.getincrementaldecoder('utf8')('replace')
    mixed=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' and torch.cuda.is_bf16_supported() else nullcontext()
    with torch.inference_mode(),mixed:
        kv=Cache(m,ids,len(ids)+limit,cut,device)
        token=None
        for _ in range(limit):
            if stop.is_set():meta['stop']='cancelled';break
            p=kv.advance(token)
            if temp:
                vals,indices=p[2:].topk(a.get('top_k',40))
                choice=torch.multinomial((vals.clamp_min(1e-30).log()/temp).softmax(0),1,generator=rng)
                token=int(indices[choice].item())+2
            else:token=int(p[2:].argmax().item())+2
            meta['completion_tokens']+=1
            if token==2:meta['stop']='eos';break
            piece=decoder.decode(c.TOK.token_bytes(token))
            if piece:yield piece
        tail=decoder.decode(b'',final=True)
        if tail:yield tail
