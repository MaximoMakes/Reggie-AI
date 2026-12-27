"""Portable transport layer for immutable RT3 artifacts."""
import hashlib,json,shutil,tempfile
from pathlib import Path
from reggie import Reader,require,dump,unique,atomic,fingerprint,BLOCK,sha,HEADER,MAGIC

def split(source,folder,mib=40):
    require(type(mib)==int and 1<=mib<=4096,'shard MiB')
    r=Reader(source);r.verify()
    folder=Path(folder)
    folder.mkdir()
    chunks=[]
    for start in range(0,len(r._map),mib*BLOCK):
        b=memoryview(r._map)[start:start+mib*BLOCK]
        chunks.append(sha(b))
        (folder/('%06d.part'%(len(chunks)-1))).write_bytes(b)
    (folder/'parts.json').write_bytes(dump(dict(version=1,sha256=sha(r._map),parts=chunks)))

def join(folder,target,pin=None):
    folder=Path(folder)
    manifest=folder/'parts.json'
    require(manifest.stat().st_size<=16*BLOCK,'part manifest size')
    doc=json.loads(manifest.read_text(),object_pairs_hook=unique)
    require(doc['version']==1 and isinstance(doc['parts'],list) and 0<len(doc['parts'])<=200000,'parts')
    def write(out):
        total=hashlib.sha256()
        for i,expected in enumerate(doc['parts']):
            h=hashlib.sha256()
            with (folder/('%06d.part'%i)).open('rb') as f:
                for b in iter(lambda:f.read(BLOCK),b''):
                    total.update(b);h.update(b);out.write(b)
            require(h.hexdigest()==expected,'part mismatch '+str(i))
        require(total.hexdigest()==doc['sha256'] and (pin is None or total.hexdigest()==pin),'file mismatch')
    atomic(target,write)

def delta(base,new,patch):
    a,b=Reader(base),Reader(new)
    a.verify();b.verify()
    require(a.config==b.config and a.tokenizer==b.tokenizer,'incompatible models')
    def write(f):
        f.write(b'RT3DIFF1'+hashlib.sha256(a._map).digest()+hashlib.sha256(b._map).digest()+len(b._map).to_bytes(8,'little'))
        for off in range(0,len(b._map),BLOCK):
            chunk=b._map[off:off+BLOCK]
            if a._map[off:off+len(chunk)]==chunk:f.write(b'=')
            else:f.write(b'+'+chunk)
    atomic(patch,write)

def apply(base,patch,target,pin=None):
    a=Reader(base)
    with open(patch,'rb') as f:
        header=f.read(80)
        require(len(header)==80 and header[:8]==b'RT3DIFF1' and hashlib.sha256(a._map).digest()==header[8:40],'wrong base')
        size=int.from_bytes(header[72:],'little')
        require(0<size<=len(a._map)+Path(patch).stat().st_size,'target size')
        def write(out):
            h=hashlib.sha256()
            for off in range(0,size,BLOCK):
                op=f.read(1)
                require(op in (b'=',b'+'),'patch opcode')
                n=min(BLOCK,size-off)
                data=f.read(n) if op==b'+' else a._map[off:off+n]
                require(len(data)==n,'short block')
                h.update(data);out.write(data)
            require(not f.read(1) and h.digest()==header[40:72] and (pin is None or h.hexdigest()==pin),'patch mismatch')
        atomic(target,write)

def message(path):
    return b'ReggieTensor-3.0/file-sha256\0'+bytes.fromhex(fingerprint(path))

def sign(path,key,out):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k=load_pem_private_key(Path(key).read_bytes(),password=None)
    require(isinstance(k,Ed25519PrivateKey),'Ed25519 required')
    sig=k.sign(message(path))
    atomic(out,lambda f:f.write(sig))

def authenticate(path,key,sig):
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    k=load_pem_public_key(Path(key).read_bytes())
    require(isinstance(k,Ed25519PublicKey) and Path(sig).stat().st_size==64,'Ed25519 required')
    k.verify(Path(sig).read_bytes(),message(path))
