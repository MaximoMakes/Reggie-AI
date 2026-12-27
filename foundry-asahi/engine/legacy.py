"""ReggieTensor 1.0. Data-only, little endian, 64-byte aligned."""
import argparse, hashlib, json, math, os, struct, tempfile
from pathlib import Path
import numpy as np

HEADER=struct.Struct('<8sHHIQQ32s')
MAGIC=b'REGGIE01'
TYPES={'f32':'<f4','f16':'<f2','i32':'<i4','i8':'i1','u8':'u1'}
LIMIT=16*1024**2

def align(n):return (n+63)//64*64

def require(ok,msg):
    if not ok:raise ValueError(msg)

def unique(pairs):
    result={}
    for k,v in pairs:
        require(k not in result,'duplicate key')
        result[k]=v
    return result

def dump(d):
    return json.dumps(d,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def save(path,weights,metadata,tokenizer):
    """Write a new checkpoint atomically. Explicitly replaces the destination."""
    path=Path(path)
    entries=[]
    body=bytearray()
    require(0<len(weights)<=65536,'invalid tensor count')
    for name,a in sorted(weights.items()):
        require(isinstance(name,str) and 0<len(name)<=512,'tensor name')
        a=np.asarray(a)
        code=next((k for k,v in TYPES.items() if np.dtype(v)==a.dtype.newbyteorder('<')),None)
        require(code and a.ndim<=16 and a.size>0,'unsupported array')
        require(np.isfinite(a).all(),'nonfinite values')
        body.extend(bytes(align(len(body))-len(body)))
        entries.append(dict(name=name,shape=list(a.shape),dtype=code,offset=len(body),size=a.nbytes))
        body.extend(a.astype(TYPES[code],copy=False).tobytes(order='C'))
    require(isinstance(metadata,dict) and isinstance(tokenizer,dict),'metadata')
    j=dump(dict(metadata=metadata,tokenizer=tokenizer,tensors=entries))
    require(len(j)<=LIMIT,'oversized manifest')
    prefix=j+bytes(align(len(j))-len(j))
    sha=hashlib.sha256(prefix)
    sha.update(body)
    header=HEADER.pack(MAGIC,1,0,len(entries),len(j),len(body),sha.digest())
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            f.write(header)
            f.write(prefix)
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp:tmp.unlink(missing_ok=True)

def load(path,expected_sha256=None):
    """Read-only NumPy views backed by a verified immutable snapshot."""
    data=Path(path).read_bytes()
    if expected_sha256:
        require(hashlib.sha256(data).hexdigest()==expected_sha256,'file pin mismatch')
    require(len(data)>=64,'short header')
    magic,major,minor,count,n,b,digest=HEADER.unpack_from(data)
    base=64+align(n)
    require((magic,major,minor)==(MAGIC,1,0),'unsupported format')
    require(0<n<=LIMIT and 0<count<=65536 and base+b==len(data),'length mismatch')
    require(hashlib.sha256(memoryview(data)[64:]).digest()==digest,'checksum mismatch')
    require(not any(data[64+n:base]),'manifest padding')
    m=json.loads(data[64:64+n].decode(),object_pairs_hook=unique)
    require(set(m)=={'metadata','tokenizer','tensors'} and isinstance(m['metadata'],dict)
            and isinstance(m['tokenizer'],dict) and isinstance(m['tensors'],list)
            and len(m['tensors'])==count,'manifest')
    arrays={}
    end=0
    for row in m['tensors']:
        name,shape,code,off,size=[row[k] for k in ('name','shape','dtype','offset','size')]
        require(isinstance(name,str) and 0<len(name)<=512 and name not in arrays,'name')
        require(isinstance(shape,list) and len(shape)<=16 and all(type(x)==int and x>0 for x in shape),'shape')
        require(code in TYPES and type(off)==type(size)==int,'type')
        dt=np.dtype(TYPES[code])
        require(off==align(end) and size==math.prod(shape)*dt.itemsize and off+size<=b,'range')
        require(not any(data[base+end:base+off]),'tensor padding')
        a=np.frombuffer(data,dtype=dt,count=math.prod(shape),offset=base+off).reshape(shape)
        require(np.isfinite(a).all(),'nonfinite tensor')
        arrays[name]=a
        end=off+size
    require(end==b,'trailing data')
    return arrays,m['metadata'],m['tokenizer']

def runtime(path):
    from reggie_lab.models import build_model, ModelConfig
    from reggie_lab.tokenizer import RawByteTokenizer,ByteBPETokenizer,UnigramByteTokenizer
    arrays,meta,t=load(path)
    require(meta['engine']=='reggie-v3-fp32','incompatible engine')
    tok={'raw_byte':lambda:RawByteTokenizer(),'byte_bpe':lambda:ByteBPETokenizer.from_dict(t),
         'unigram_byte':lambda:UnigramByteTokenizer.from_dict(t)}[t['kind']]()
    cfg=ModelConfig(**meta['config'])
    require(tok.to_dict()==t and tok.vocab_size==cfg.vocab_size,'tokenizer mismatch')
    model=build_model(cfg,seed=0)
    require(set(arrays)==set(model.params) and all(a.dtype==np.float32 for a in arrays.values()),'weights')
    model.load_weights(arrays)
    return model,tok

def convert(folder,path):
    from reggie_lab.utils import load_safe_tensors
    folder=Path(folder)
    m=json.loads((folder/'manifest.json').read_text())
    require(m['precision']=='float32','use native FP32 bundle')
    w,meta,h=load_safe_tensors(folder/'model.rgt')
    t=(folder/'tokenizer.json').read_bytes()
    require(h==m['model_sha256'] and hashlib.sha256(t).hexdigest()==m['tokenizer_sha256'],'source mismatch')
    require(all(a.dtype==np.float32 for a in w.values()),'expected FP32')
    save(path,w,dict(meta,engine='reggie-v3-fp32',source_sha256=h),json.loads(t))
    runtime(path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest='cmd',required=True)
    c=s.add_parser('convert')
    c.add_argument('folder')
    c.add_argument('file')
    s.add_parser('inspect').add_argument('file')
    g=s.add_parser('generate')
    g.add_argument('file')
    g.add_argument('prompt')
    g.add_argument('--note',default='')
    args=p.parse_args()
    if args.cmd=='convert':
        if Path(args.file).exists():p.error('choose a new output filename')
        convert(args.folder,args.file)
    if args.cmd=='generate':
        from reggie_lab.inference import generate_text
        model,tok=runtime(args.file)
        print(generate_text(model,tok,'lookup',args.prompt,[{'id':'s1','text':args.note}] if args.note else [],max_tokens=64)[0])
    else:
        w,m,t=load(args.file)
        print(json.dumps(dict(tensors=len(w),elements=sum(a.size for a in w.values()),metadata=m,
            tokenizer=t.get('kind'),sha256=hashlib.sha256(Path(args.file).read_bytes()).hexdigest()),indent=2))
