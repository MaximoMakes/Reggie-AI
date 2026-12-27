"""ReggieTensor 3.0. Weights only. NumPy + the bundled RT2 codec."""
from pathlib import Path
import hashlib, json, mmap, os, tempfile, struct, math, re, sys
import numpy as np
import rt2
from legacy import require, unique, dump

HEADER = struct.Struct('<8sHHIQQ32s')
MAGIC = b'REGGIE03'
ALIGN = 4096
BLOCK = 1 << 20
LIMIT = 32 << 20
sha = rt2.sha

def align(n):
    return (n+ALIGN-1)//ALIGN*ALIGN

def fingerprint(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(BLOCK),b''):
            h.update(chunk)
    return h.hexdigest()

def contract(meta):
    if meta.get('model')!='FG3':
        return {'architecture':'opaque'}
    r=meta.get('factor')
    require(type(r)==int and 1<=r<=6 and meta.get('depth')==16 and
            type(meta.get('context'))==int and meta['context']>0,'invalid FG3 config')
    return dict(architecture='FG3',width=256*r,layers=16,heads=8*r,ff=1024*r,
                context=meta['context'],vocab=2048,activation='gelu_tanh',
                position='learned',tied_output='wte.weight',logit_divisor=r)

def check_fg3(cfg,index):
    if cfg['architecture']!='FG3':return
    d=cfg['width']
    want={'wte.weight':[2048,d],'wpe.weight':[cfg['context'],d],
          'lnf.weight':[d],'lnf.bias':[d]}
    for i in range(16):
        for k,shape in [('ln1',[d]),('ln2',[d]),('attn.wqkv',[3*d,d]),
                        ('attn.wo',[d,d]),('w1',[4*d,d]),('w2',[d,4*d])]:
            prefix=f'blocks.{i}.{k}.'
            want[prefix+'weight']=shape
            want[prefix+'bias']=shape[:1]
    require(want.keys()==index.keys(),'FG3 parameter names')
    for k,s in want.items():
        require(index[k]['shape']==s and index[k]['codec'] in ('f16','f32','q4g32','q8g32'),'FG3 shape or type '+k)

def raw(reader,name):
    r=reader.index[name]
    start=reader.base+r['offset']
    buf=memoryview(reader._map)[start:start+r['size']]
    require(sha(buf)==r['sha256'],'corrupt tensor '+name)
    return buf

class Reader:
    def __init__(self,path,pin=None):
        with open(path,'rb') as f:
            require(os.fstat(f.fileno()).st_size>=HEADER.size,'short header')
            self._map=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        data=self._map
        magic,v,m,count,n,size,digest=HEADER.unpack_from(data)
        require((magic,v,m)==(MAGIC,3,0),'expected RT3.0')
        self.base=align(64+n)
        require(0<n<=LIMIT and 0<count<=65536 and self.base+size==len(data),'file length')
        j=data[64:64+n]
        require(hashlib.sha256(j).digest()==digest and not any(data[64+n:self.base]),'manifest damaged')
        self.root=digest.hex()
        require(pin is None or pin==self.root,'untrusted manifest')
        doc=json.loads(j.decode(),object_pairs_hook=unique)
        require(isinstance(doc,dict) and set(doc)=={'metadata','tokenizer','tensors','contract','origin'} and dump(doc)==j,'manifest schema')
        self.metadata,self.tokenizer,self.origin=doc['metadata'],doc['tokenizer'],doc['origin']
        require(all(isinstance(x,dict) for x in (self.metadata,self.tokenizer,self.origin)),'object fields')
        self.config=contract(self.metadata)
        require(dump(self.config)==dump(doc['contract']),'architecture mismatch')
        require(isinstance(doc['tensors'],list) and len(doc['tensors'])==count,'tensor count')
        self.index={}
        end=0
        for r in doc['tensors']:
            require(isinstance(r,dict) and set(r)=={'name','offset','size','shape','codec','sha256'},'tensor fields')
            k,o,s=r['name'],r['offset'],r['size']
            require(isinstance(k,str) and 0<len(k)<=512 and k not in self.index,'duplicate or invalid name')
            require(type(o)==type(s)==int and o==align(end) and o+s<=size and
                    s==rt2.layout(r['shape'],r['codec']),'invalid layout')
            require(isinstance(r['sha256'],str) and re.fullmatch('[0-9a-f]{64}',r['sha256']),'tensor hash')
            require(not any(data[self.base+end:self.base+o]),'nonzero padding')
            self.index[k]=r
            end=o+s
        require(end==size,'trailing data')
        check_fg3(self.config,self.index)

    def __getitem__(self,name):
        r=self.index[name]
        return rt2.unpack(raw(self,name),r['shape'],r['codec'])

    def verify(self):
        for name in self.index:self[name]

    def linear(self,name,x,rows=128):
        """Bounded temporary dequantization for group-32 matrices."""
        r=self.index[name]
        require(len(r['shape'])==2 and type(rows)==int and rows>0,'matrix and tile size')
        m,n=r['shape']
        x=np.asarray(x,dtype=np.float32)
        require(x.ndim>=1 and x.shape[-1]==n,'input shape')
        if r['codec'] not in rt2.QUANT:return x@self[name].astype(np.float32,copy=False).T
        b=raw(self,name)
        out=np.empty((*x.shape[:-1],m),np.float32)
        stride=n//(2 if r['codec']=='q4g32' else 1)
        q=m*n//8
        for i in range(0,m,rows):
            j=min(i+rows,m)
            packed=bytes(b[i*n//8:j*n//8])+bytes(b[q+i*stride:q+j*stride])
            out[...,i:j]=x@rt2.unpack(packed,[j-i,n],r['codec']).T
        return out

def atomic(path,write,replace=False):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        if replace:os.replace(tmp,path)
        elif os.name=='nt':os.rename(tmp,path)
        else:os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)

def emit(path,metadata,tokenizer,encoded,origin,version=3,replace=False):
    pad=align if version==3 else rt2.align
    entries=[]
    with tempfile.TemporaryFile(dir=Path(path).parent) as body:
        for k,shape,codec,b in encoded:
            require(len(b)==rt2.layout(shape,codec),'wrong encoded size')
            body.write(bytes(pad(body.tell())-body.tell()))
            entries.append(dict(name=k,shape=shape,codec=codec,offset=body.tell(),size=len(b),sha256=sha(b)))
            body.write(b)
        require(0<len(entries)<=65536 and isinstance(metadata,dict) and isinstance(tokenizer,dict),'manifest')
        doc=dict(metadata=metadata,tokenizer=tokenizer,tensors=entries)
        if version==3:
            cfg=contract(metadata)
            check_fg3(cfg,{r['name']:r for r in entries})
            doc.update(contract=cfg,origin=origin)
        j=dump(doc)
        require(len(j)<=(LIMIT if version==3 else rt2.LIMIT),'manifest too large')
        h=HEADER.pack(MAGIC if version==3 else rt2.MAGIC,version,0,len(entries),len(j),body.tell(),hashlib.sha256(j).digest())
        def write(f):
            import shutil
            f.write(h);f.write(j)
            f.write(bytes(pad(f.tell())-f.tell()))
            body.seek(0)
            shutil.copyfileobj(body,f,BLOCK)
        atomic(path,write,replace)

def open_model(path,pin=None):
    with open(path,'rb') as f:magic=f.read(8)
    if magic==rt2.MAGIC:return rt2.Reader(path,pin)
    return Reader(path,pin)

def convert(src,dst,mode='native',version=3):
    require(mode in ('native','q4g32','q8g32','adaptive') and version in (2,3),'mode')
    require(version==3 or mode=='native','export RT2 without further conversion')
    r=open_model(src)
    def tensors():
        for k,t in r.index.items():
            shape,c=t['shape'],t['codec']
            if mode!='native' and c in ('f16','f32') and len(shape)==2 and shape[1]%32==0 and k not in ('wpe.weight','wte.weight'):
                a=r[k].astype(np.float32,copy=False)
                if mode=='adaptive':
                    c='q4g32'
                    trial=rt2.pack(a,c)
                    restored=rt2.unpack(trial,shape,c)
                    err=np.sqrt(np.mean(np.square(restored-a,dtype=np.float64)))
                    scale=np.sqrt(np.mean(np.square(a,dtype=np.float64)))
                    if err>0.08*scale:c='q8g32'
                else:c=mode
                yield k,shape,c,rt2.pack(a,c)
            else:
                r[k]
                yield k,shape,c,raw(r,k)
    emit(dst,r.metadata,r.tokenizer,tensors(),dict(parent_sha256=sha(r._map),mode=mode),version)

def save(path,weights,metadata,tokenizer,mode='native',overrides=None):
    """FG3-compatible atomic replacement. No precision change unless requested."""
    overrides=overrides or {}
    require(mode in ('native','f16','q8g32','q4g32') and overrides.keys()<=weights.keys(),'save options')
    def tensors():
        for k in sorted(weights):
            require(isinstance(k,str) and 0<len(k)<=512,'tensor name')
            a=np.asarray(weights[k])
            dt=next((key for key,v in rt2.TYPES.items() if np.dtype(v)==a.dtype.newbyteorder('<')),None)
            require(dt and np.isfinite(a).all(),'bad dtype or nonfinite array')
            eligible=dt=='f32' and a.ndim==2 and a.shape[-1]%32==0
            c=overrides.get(k,mode if eligible else 'native')
            require(c=='native' or (dt=='f32' and c in ('f16',*rt2.QUANT)),'override')
            if c=='native':c=dt
            yield k,list(a.shape),c,rt2.pack(a,c)
    emit(path,metadata,tokenizer,tensors(),dict(mode=mode),replace=True)

def load(path,expected_sha256=None):
    with open(path,'rb') as f:
        if f.read(8)!=MAGIC:return rt2.load(path,expected_sha256)
    r=Reader(path)
    require(expected_sha256 is None or sha(r._map)==expected_sha256,'file pin')
    return {k:r[k] for k in r.index},r.metadata,r.tokenizer

