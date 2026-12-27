"""Corpus 02. Token arrays stay on disk. The compressed source never enters a training batch."""
from pathlib import Path
import os,hashlib,json,re,math,gzip,random
import numpy as np
import core as c

SUMS='d8d5e0878bd9ccfa983a6dedd751df45c2fa5730ec1a9ba848fe84f1749c0d56'
def root():
    return Path(os.environ.get('FOUNDRY_CORPUS',c.ASSETS['corpus']))

def catalog():
    p=root()/'catalog.json'
    c.check(c.digest(p)==c.ASSETS['catalog_sha256'],'Corpus catalog is not pinned')
    return c.read(p)

def checked_path(name,ext):
    p=root()/'SHA256SUMS'
    c.check(c.digest(p)==SUMS,'Corpus checksum list changed')
    files={s[66:]:s[:64] for s in p.read_text().splitlines()}
    rel=f'{name}/train.{ext}'
    c.check(rel in files,'Unlisted source')
    return root()/rel,files[rel]

def verify_math(row):
    """Independent exact arithmetic for three template types. No eval of user code."""
    p,a=row['prompt'],row['answer']
    f=row.get('family')
    if f=='coffee':
        nums=re.findall(r'\d+',p)
        if len(nums)!=4:return False
        dose,one,ratio,first=map(int,nums)
        return one==1 and a==f'Add {dose*ratio-first} g more water. The target is {dose*ratio} g and the first pour counts toward it.'
    if f=='programming':
        m=re.search(r'return x ([*+-]) (\d+)\n\nprint\(adjust\((\d+)\)\)',p)
        if not m:return False
        op,b,x=m.groups();x=int(x);b=int(b)
        y={'+':x+b,'-':x-b,'*':x*b}[op]
        return a==f'It prints {y}. The call substitutes {x} for x, so the expression evaluates to {x} {op} {b} = {y}.'
    if f=='motion':
        m=re.search(r'travelling (\d+) (\w+) in (\d+) seconds',p)
        if not m:return False
        d,u,t=m.groups();d=int(d);t=int(t)
        return t>0 and d%t==0 and a==f'Divide distance by elapsed time. For the first cart, {d} {u} / {t} s = {d//t} {u}/s.'
    return False

def practice_index():
    p,h=checked_path('fresh/practice','jsonl.gz')
    cache=c.DATA/'rule-v1.json'
    if cache.exists():
        obj=c.read(cache)
        if obj.get('source')==h and obj.get('sha')==hashlib.sha256(json.dumps(obj['entries']).encode()).hexdigest():
            return obj['entries']
    c.check(c.digest(p)==h,'Practice labels changed')
    result=[]
    with gzip.open(p,'rt',encoding='utf8') as src:
        for i,line in enumerate(src):
            r=json.loads(line)
            if verify_math(r):result.append([i,r['answer_start'],r['family']])
    c.atomic(cache,dict(source=h,entries=result,sha=hashlib.sha256(json.dumps(result).encode()).hexdigest()))
    return result

class Stream:
    def __init__(self,entry,limit,check_files):
        self.name=entry['folder']
        c.check(not self.name.startswith('added/smol'),'Chat rows require review. Use the blind review flow to import approved answers.')
        c.check(entry['split']=='train' and entry['tokenizer']==c.digest(c.VOCAB),'Not a compatible training split')
        self.limit=limit
        self.pins={}
        for ext,dtype in [('idx','<u8'),('bin','<u2')]:
            path,h=checked_path(self.name,ext)
            if check_files:c.check(c.digest(path)==h,'Checksum failed '+str(path))
            self.pins[ext]=h
            setattr(self,ext,np.memmap(path,dtype=dtype,mode='r'))
        c.check(len(self.bin)==entry['tokens'] and self.idx[0]==0 and len(self.idx)==entry['documents']+1 and
                self.idx[-1]==len(self.bin) and (self.idx[:-1]<self.idx[1:]).all(),'Bad document index')
        self.labels=None
        lengths=np.diff(self.idx).astype(np.int64)
        if self.name=='fresh/practice':
            self.labels=[r for r in practice_index() if lengths[r[0]]<=limit]
            self.pins['rules']=hashlib.sha256(json.dumps(self.labels).encode()).hexdigest()
            self.windows=len(self.labels)
        else:
            # Each window starts with the preceding token. The targets partition a document.
            self.ends=np.cumsum((lengths-2)//(limit-1)+1)
            self.windows=int(self.ends[-1])
        c.check(self.windows>0,'No eligible windows')
    def get(self,i):
        c.check(0<=i<self.windows,'Invalid window')
        if self.labels is not None:
            doc,start,skill=self.labels[i];offset=0
        else:
            doc=int(np.searchsorted(self.ends,i,side='right'))
            offset=(i-(int(self.ends[doc-1]) if doc else 0))*(self.limit-1)
            start=1;skill='prose'
        lo=int(self.idx[doc])+offset;hi=min(lo+self.limit,int(self.idx[doc+1]))
        ids=self.bin[lo:hi].tolist()
        c.check(1<=start<len(ids) and max(ids)<2048,'Invalid tokens')
        return dict(id=f'{self.name}:{i}',group=f'{self.name}:{doc}',offset=offset,skill=skill,
                    split='train',ids=ids,start=start)
class Mixer:
    def __init__(self,weights,limit=256,verify=False):
        c.check(isinstance(weights,dict) and weights and 16<=limit<=1024,'Select a corpus source')
        idx={r['folder']:r for r in catalog()['train']['streams']}
        self.names=sorted(weights)
        self.weights=[float(weights[n]) for n in self.names]
        c.check(all(0<w<=10000 and math.isfinite(w) for w in self.weights),'Invalid mix')
        self.parts={n:Stream(idx[n],limit,verify) for n in self.names}
        self.pins={n:s.pins for n,s in self.parts.items()}
    def sample(self,rng,batch):
        return [s.get(rng.randrange(s.windows)) for s in rng.choices(list(self.parts.values()),self.weights,k=batch)]
    def summary(self):
        return {n:dict(windows=v.windows,weight=self.weights[i],bytes=v.bin.nbytes) for i,(n,v) in enumerate(self.parts.items())}

def retention():
    """Same two public dev slices for all arms. Small BPB probes, not a final score."""
    out={}
    for lane in ['english','stories']:
        p=root()/'legacy'/lane
        if not (p/'dev.bin').is_file():continue
        doc=next(x for x in catalog()['dev']['streams'] if x['folder']=='legacy/'+lane)
        c.check(c.digest(p/'dev.bin')==doc['sha256'],'Dev source changed')
        idx=np.fromfile(p/'dev.idx',dtype='<u8')
        data=np.fromfile(p/'dev.bin',dtype='<u2')
        out[lane]=[]
        for i in range(8):
            ids=data[int(idx[i]):min(int(idx[i+1])-1,int(idx[i])+129)].tolist()
            out[lane].append(dict(ids=ids,start=1))
    return out

