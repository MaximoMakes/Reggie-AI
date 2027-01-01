"""ReggieTensor 2.0 | Python 3.10+, NumPy."""
import argparse, hashlib, json, math, mmap, os, shutil, struct, tempfile
from pathlib import Path
import numpy as np
from legacy import TYPES, align, dump, unique, require

HEADER=struct.Struct('<8sHHIQQ32s')
MAGIC=b'REGGIE02'
LIMIT=16<<20
QUANT={'q4g32':7,'q8g32':127}
def sha(b):return hashlib.sha256(b).hexdigest()

def layout(shape,codec):
    require(isinstance(shape,list) and len(shape)<=16 and
            all(type(i)==int and i>0 for i in shape),'shape')
    n=math.prod(shape)
    if codec in TYPES:return n*np.dtype(TYPES[codec]).itemsize
    require(codec in QUANT and len(shape)==2 and shape[-1]%32==0,'codec or group shape')
    return n//32*(20 if codec=='q4g32' else 36)

def pack(a,codec):
    if codec in TYPES:
        out=a.astype(TYPES[codec],copy=False)
        require(np.isfinite(out).all(),'nonfinite conversion')
        return out.tobytes(order='C')
    g=a.astype('<f4',copy=False).reshape(-1,32)
    bound=QUANT[codec]
    scales=np.max(np.abs(g),axis=1)/bound
    scales[scales==0]=1
    require(np.isfinite(scales).all(),'invalid scale')
    q=np.clip(np.rint(g/scales[:,None]),-bound,bound).astype('i1')
    if codec=='q4g32':
        u=q.view('u1')&15
        q=u[:,0::2]|(u[:,1::2]<<4)
    return scales.astype('<f4',copy=False).tobytes()+q.tobytes()

def unpack(buf,shape,codec):
    if codec in TYPES:
        a=np.frombuffer(buf,dtype=TYPES[codec]).reshape(shape)
    else:
        groups=math.prod(shape)//32
        scales=np.frombuffer(buf,'<f4',groups)
        require(np.isfinite(scales).all() and (scales>0).all(),'invalid scale')
        q=np.frombuffer(buf,'i1',offset=groups*4)
        if codec=='q4g32':
            u=q.view('u1')
            q=np.empty(len(u)*2,dtype='i1')
            q[::2]=((u&15)^8)-8
            q[1::2]=((u>>4)^8)-8
        require(q.min()>=-QUANT[codec],'reserved quantized value')
        a=(scales[:,None]*q.reshape(-1,32)).reshape(shape)
    require(np.isfinite(a).all(),'nonfinite values')
    a.setflags(write=False)
    return a

def save(path,weights,metadata,tokenizer,mode='native',overrides=None):
    """Atomically replace path after writing a complete checkpoint."""
    path=Path(path)
    overrides=overrides or {}
    require(mode in ('native','f16','q8g32','q4g32') and
            overrides.keys()<=weights.keys(),'unknown mode or tensor')
    require(0<len(weights)<=65536 and isinstance(metadata,dict) and isinstance(tokenizer,dict),'manifest')
    entries=[]
    with tempfile.TemporaryFile(dir=path.parent) as body:
        for name in sorted(weights):
            require(isinstance(name,str) and 0<len(name)<=512,'tensor name')
            a=np.asarray(weights[name])
            dt=next((k for k,v in TYPES.items() if np.dtype(v)==a.dtype.newbyteorder('<')),None)
            require(dt and np.isfinite(a).all(),'unsupported array')
            eligible=dt=='f32' and a.ndim==2 and a.shape[-1]%32==0
            codec=overrides.get(name,mode if eligible else 'native')
            require(codec=='native' or (dt=='f32' and codec in ('f16',*QUANT)),'bad override')
            if codec=='native':codec=dt
            size=layout(list(a.shape),codec)
            buf=pack(a,codec)
            require(len(buf)==size,'encoded size')
            body.write(bytes(align(body.tell())-body.tell()))
            entries.append(dict(name=name,shape=list(a.shape),codec=codec,offset=body.tell(),
                                size=size,sha256=sha(buf)))
            body.write(buf)
            del buf
        j=dump(dict(metadata=metadata,tokenizer=tokenizer,tensors=entries))
        require(len(j)<=LIMIT,'manifest limit')
        h=HEADER.pack(MAGIC,2,0,len(entries),len(j),body.tell(),hashlib.sha256(j).digest())
        body.seek(0)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
                tmp=Path(f.name)
                f.write(h)
                f.write(j)
                f.write(bytes(align(len(j))-len(j)))
                shutil.copyfileobj(body,f,1024*1024)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            if tmp:tmp.unlink(missing_ok=True)

class Reader:
    """Open immutable local files. Views keep the mapping alive after reader deletion."""
    def __init__(self,path,pin=None):
        with open(path,'rb') as f:
            require(os.fstat(f.fileno()).st_size>=64,'short header')
            self._map=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        data=self._map
        magic,major,minor,count,n,b,digest=HEADER.unpack_from(data)
        require((magic,major,minor)==(MAGIC,2,0),'expected ReggieTensor 2.0')
        self.base=64+align(n)
        require(0<n<=LIMIT and 0<count<=65536 and self.base+b==len(data),'length mismatch')
        j=data[64:64+n]
        require(hashlib.sha256(j).digest()==digest and not any(data[64+n:self.base]),'manifest damaged')
        self.root=digest.hex()
        if pin is not None:require(pin==self.root,'untrusted manifest')
        doc=json.loads(j.decode(),object_pairs_hook=unique)
        require(set(doc)=={'metadata','tokenizer','tensors'} and isinstance(doc['metadata'],dict)
                and isinstance(doc['tokenizer'],dict) and isinstance(doc['tensors'],list)
                and len(doc['tensors'])==count and dump(doc)==j,'noncanonical manifest')
        self.metadata,self.tokenizer=doc['metadata'],doc['tokenizer']
        self.index={}
        end=0
        for r in doc['tensors']:
            require(set(r)=={'name','shape','codec','offset','size','sha256'},'entry keys')
            name,off,size=r['name'],r['offset'],r['size']
            require(isinstance(name,str) and 0<len(name)<=512 and name not in self.index,'name')
            require(type(off)==type(size)==int and off==align(end) and off+size<=b and
                    size==layout(r['shape'],r['codec']),'tensor range')
            require(not any(data[self.base+end:self.base+off]),'nonzero padding')
            require(isinstance(r['sha256'],str) and len(r['sha256'])==64 and
                    all(c in '0123456789abcdef' for c in r['sha256']),'digest')
            self.index[name]=r
            end=off+size
        require(end==b,'trailing bytes')

    def __getitem__(self,name):
        r=self.index[name]
        start=self.base+r['offset']
        buf=memoryview(self._map)[start:start+r['size']]
        require(sha(buf)==r['sha256'],'corrupt tensor '+name)
        return unpack(buf,r['shape'],r['codec'])

    def verify(self):
        for k in self.index:self[k]

def load(path,expected_sha256=None):
    with open(path,'rb') as f:version=f.read(8)
    if version==b'REGGIE01':
        from legacy import load as old
        return old(path,expected_sha256)
    r=Reader(path)
    if expected_sha256 is not None:require(sha(r._map)==expected_sha256,'file pin mismatch')
    return {k:r[k] for k in r.index},r.metadata,r.tokenizer

def runtime(path,pin=None):
    from reggie_lab.models import ModelConfig,build_model
    from reggie_lab.tokenizer import RawByteTokenizer
    r=Reader(path,pin)
    t=RawByteTokenizer()
    config=dict(arch='M4',vocab_size=270,d_model=128,n_layers=3,n_heads=4,d_ff=256,
                max_seq_len=512,dropout=0.05,tie_embeddings=True)
    require(r.metadata['engine']=='reggie-v3-fp32' and r.metadata['config']==config and
            r.tokenizer==t.to_dict(),'example runner supports V3 raw-byte only')
    model=build_model(ModelConfig(**config),seed=0)
    require(model.params.keys()==r.index.keys(),'tensor names')
    for name,orig in model.params.items():
        entry=r.index[name]
        require(entry['shape']==list(orig.shape) and entry['codec'] in ('f32','f16',*QUANT),'schema '+name)
        model.params[name]=r[name].astype(np.float32,copy=False)
    return model,t

if __name__=='__main__':
    from collections import Counter
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['upgrade','inspect','verify','generate'])
    p.add_argument('file')
    p.add_argument('--out')
    p.add_argument('--mode',choices=['native','f16',*QUANT],default='native')
    p.add_argument('--pin',help='trusted manifest digest for v2 input')
    p.add_argument('--prompt',default='When does the hall open?')
    p.add_argument('--note',default='The hall opens at 6 pm.')
    a=p.parse_args()
    if a.action=='upgrade':
        if not a.out or Path(a.out).exists() or a.pin:p.error('use a fresh --out and no --pin')
        w,m,t=load(a.file)
        save(a.out,w,m,t,a.mode)
        a.file=a.out
    r=Reader(a.file,a.pin)
    if a.action=='generate':
        from reggie_lab.inference import generate_text
        model,t=runtime(a.file,a.pin)
        print(generate_text(model,t,'lookup',a.prompt,[dict(id='s1',text=a.note)])[0])
    else:
        if a.action!='inspect':r.verify()
        print(json.dumps(dict(manifest_pin=r.root,tensors=len(r.index),bytes=len(r._map),
            codecs=Counter(e['codec'] for e in r.index.values()),verified=a.action!='inspect'),indent=2))
