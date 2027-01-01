"""Foundry 1.5.0 local project, validated data and immutable run recipes."""
from pathlib import Path
import os,sys,hashlib,json,sqlite3,time,unicodedata,random,uuid,re,tempfile,contextlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
from tokenizer import load_tokenizer
location=ROOT/'project-path.txt'
default_project=Path(location.read_text(encoding='utf-8-sig').strip()) if location.exists() else ROOT/'project'
DATA=Path(os.getenv('FOUNDRY_HOME',default_project)).resolve()
RUNS=DATA/'runs'
# Source editions start with an empty registry. Imports live in the project.
ASSETS=dict(models={k:dict(path=str(DATA/'parents'/(k+'.reggie')),sha256='',bytes=0)
                    for k in ('parent_v2','parent_v3','previous_v2')},
            corpus=str(DATA/'corpus'),catalog_sha256='',tokenizer_sha256='72725ddf921f8848804a5b523218f0acde5c59f6f942c02d27fa8bc42128291a')
settings=DATA/'local-assets.json'
if settings.is_file():
    local=json.loads(settings.read_text(encoding='utf-8-sig'))
    for key,row in local.get('models',{}).items():
        if key in ASSETS['models'] and re.fullmatch('[0-9a-f]{64}',row.get('sha256','')):
            ASSETS['models'][key]=dict(row,path=str(Path(row['path']).resolve()))
    for key in ('corpus','catalog_sha256','sums_sha256'):
        if key in local:ASSETS[key]=local[key]
VOCAB=ROOT/'engine/fresh_digit_bpe_2048.json'
TOK=load_tokenizer(VOCAB)
def check(test,msg):
    if not test:raise ValueError(msg)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):
    p=Path(p)
    try:return json.loads(p.read_text(encoding='utf8'))
    except FileNotFoundError:
        if p.suffix!='.json' or p.resolve().parent!=ROOT/'evidence':raise
        import gzip
        with gzip.open(str(p)+'.gz','rb') as stream:
            raw=stream.read(16*1024**2+1)
        check(len(raw)<=16*1024**2,'Evidence exceeds release limits')
        return json.loads(raw.decode('utf8'))
def replace(tmp,path):
    for i in range(12):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if i==11:raise
            time.sleep(min(.02*2**i,.4))
def atomic(path,obj):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)
def parent():
    backup=DATA/'parents/original.reggie'
    if (DATA/'starter.json').is_file():
        check(backup.is_file() and digest(backup)==read(DATA/'starter.json')['sha256'],'Restore the sandbox starting weights')
        return backup
    if backup.is_file() and digest(backup) in [ASSETS['models'][k]['sha256'] for k in ('parent_v2','parent_v3')]:return backup
    for key in ['parent_v3','parent_v2']:
        entry=ASSETS['models'][key]
        p=Path(os.getenv('FOUNDRY_PARENT',entry['path']))
        if p.is_file() and digest(p)==entry['sha256']:return p
    raise ValueError('No verified 6182 parent. Set FOUNDRY_PARENT to the verified RT3 or RT2 file.')
def init():
    RUNS.mkdir(exist_ok=True,parents=True)
    check(digest(VOCAB)==ASSETS['tokenizer_sha256'],'tokenizer changed')
    with db() as c:
        c.execute('CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY,name TEXT,body TEXT,created REAL)')
        c.execute('CREATE VIRTUAL TABLE IF NOT EXISTS notes USING fts5(id UNINDEXED,line UNINDEXED,body)')
        c.execute('CREATE TABLE IF NOT EXISTS imports(id TEXT PRIMARY KEY,name TEXT,kind TEXT,data TEXT,created REAL)')
        c.execute('CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY,val TEXT)')
@contextlib.contextmanager
def db():
    c=sqlite3.connect(DATA/'foundry.sqlite',timeout=10)
    try:
        with c:yield c
    finally:c.close()
def note(name,text):
    check(text.strip() and 0<len(name)<180,'Name and note text required')
    k=hashlib.sha256((name+'\0'+text).encode()).hexdigest()
    with db() as c:
        c.execute('INSERT OR IGNORE INTO sources VALUES (?,?,?,?)',(k,name,text,time.time()))
        prev=c.execute('SELECT val FROM settings WHERE name=?',('note:'+name,)).fetchone()
        if prev:
            refs=c.execute("SELECT count(*) FROM settings WHERE name LIKE 'note:%' AND val=?",prev).fetchone()[0]
            if refs==1:c.execute('DELETE FROM notes WHERE id=?',prev)
        c.execute('INSERT OR REPLACE INTO settings VALUES (?,?)',('note:'+name,k))
        c.executemany('INSERT INTO notes VALUES (?,?,?)',[(k,i,s) for i,s in enumerate(text.splitlines(),1) if s.strip()])
    return k
def search(query):
    words=re.findall(r'\w+',query)[:20]
    if not words:return []
    match=' OR '.join('"'+w+'"' for w in words)
    with db() as c:
        return [dict(name=n,line=i,text=t) for n,i,t in c.execute('SELECT sources.name,notes.line,notes.body FROM notes JOIN sources ON sources.id=notes.id WHERE notes MATCH ? ORDER BY bm25(notes) LIMIT 6',(match,))]
def lesson():
    """Deterministic short addition with rule-checked targets and unseen operand pairs."""
    out=[]
    for i in range(96):
        a=11+i%16;b=22+i//16
        variants=[f'What is {a} plus {b}?',f'Add {a} and {b}.']
        for p in variants:
            out.append(dict(prompt=p,answer=str(a+b),group=str(i),split='dev' if i%8==0 else 'train',review='rule'))
    return out
def prepare(kind,raw,limit=256):
    check(kind in ('lesson','prose','pairs'),'unknown training purpose')
    if kind=='lesson':rows=lesson()
    elif kind=='prose':
        rows=[dict(text=s,group='source',split='train') for s in re.split(r'\n\s*\n',raw) if s.strip()]
    else:rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
    ready=[];dropped={'pending':0,'duplicate':0,'oversize':0}
    groups={};seen={}
    for i,r in enumerate(rows):
        if kind=='pairs' and r.get('review') not in ('ai-approved','human-approved'):
            dropped['pending']+=1;continue
        split=r.get('split','train')
        check(split in ('train','dev'),'Only train and dev allowed')
        if kind=='prose':
            prompt=r['text'];target='';ids=TOK.encode(prompt);start=1
        else:
            prompt=r['prompt'];target=r['answer']
            check(isinstance(prompt,str) and isinstance(target,str) and prompt.strip() and target.strip(),'Empty prompt or answer')
            prefix='User: '+prompt+'\nReggie:'
            ids=TOK.encode(prefix+' '+target)
            start=len(TOK.encode(prefix,True,False))
            check(TOK.decode(ids[start:])[0]==' '+target,'answer boundary mismatch')
        key=' '.join(unicodedata.normalize('NFC',prompt).casefold().split())
        group=str(r.get('group',key))
        check(groups.setdefault(group,split)==split,'scenario crosses splits')
        if key in seen:
            check(seen[key]==(split,target),'conflicting answer or duplicate across splits')
            dropped['duplicate']+=1;continue
        seen[key]=split,target
        if len(ids)>limit:
            dropped['oversize']+=1;continue
        ready.append(dict(id=i,split=split,ids=ids,start=start,prompt=prompt,target=target,group=group,review=r.get('review')))
    return dict(rows=ready,dropped=dropped,kind=kind)
def summary(pack):
    rows=pack['rows'];train=[r for r in rows if r['split']=='train']
    return dict(kind=pack['kind'],train=len(train),dev=sum(r['split']=='dev' for r in rows),dropped=pack['dropped'],
                processed=sum(len(r['ids'])-1 for r in train),scored=sum(len(r['ids'])-r['start'] for r in train),
                example=[dict(context=TOK.decode(r['ids'][:r['start']])[0],target=TOK.decode(r['ids'][r['start']:])[0]) for r in train[:1]])
def runpath(key):
    check(re.fullmatch('[a-zA-Z0-9_-]{1,64}',key),'bad run ID')
    return RUNS/key
def create(kind='lesson',raw='',steps=24,scope='projection',name=None):
    check(type(steps)==int and 1<=steps<=1000 and scope in ['projection','block','full'],'bad recipe')
    pack=prepare(kind,raw)
    s=summary(pack);check(s['train']>0,'No training rows after screening')
    p=parent();key=name or time.strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:5]
    folder=runpath(key);folder.mkdir()
    atomic(folder/'data.json',pack)
    if raw:(folder/'source.txt').write_bytes(raw.encode())
    cfg=dict(id=key,parent=str(p),parent_hash=digest(p),tokenizer=digest(VOCAB),dataset=digest(folder/'data.json'),
             steps=steps,scope=scope,seed=631,lr=0.0001,batch=2,summary=s,created=time.time())
    atomic(folder/'recipe.json',cfg)
    atomic(folder/'status.json',dict(state='ready',step=0))
    return key
