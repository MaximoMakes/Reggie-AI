"""Preview, classify, validate and freeze local data. Nothing is submitted to a network."""
import csv,io,json,base64,gzip,re,unicodedata,hashlib,time,math,collections
from pathlib import Path
import core as c
from core import check,TOK

MAX=12*1024*1024
REVIEWS=('ai-approved','human-approved')
secret=re.compile(r'(?i)(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:api[_-]?key|password|access_token)\s*[:=]\s*\S+|sk-[a-zA-Z0-9_-]{20,}|[\w.+-]+@[\w.-]+\.\w{2,})')
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def stable(x):return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def describe(raw,name,mapping=None):
    warnings=[]
    check(0<len(raw)<=MAX,'Empty file or >12 MiB')
    if raw[:2]==b'\x1f\x8b':
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as z:raw=z.read(MAX+1)
        check(len(raw)<=MAX,'Expanded file exceeds 12 MiB')
        if name.lower().endswith('.gz'):name=name[:-3]
    suffix=Path(name).suffix.lower()
    if suffix=='.pdf':
        from pypdf import PdfReader
        pdf=PdfReader(io.BytesIO(raw))
        check(not pdf.is_encrypted and len(pdf.pages)<=120,'PDF must be unencrypted and at most 120 pages')
        pages=[]
        for i,page in enumerate(pdf.pages):
            value=page.extract_text() or ''
            if len(value.strip())<20:warnings.append(f'Page {i+1} may need OCR')
            pages.append(value)
        warnings.append('Verify signs, units, tables and headers against the PDF before committing.')
        text='\n\n'.join(pages)
        check(len(text.encode())<=MAX,'PDF extracted text too large')
    else:
        check(suffix in ('.txt','.md','.jsonl','.csv',''),'Use TXT, Markdown, PDF, JSONL or CSV')
        text=raw.decode('utf-8-sig')
        check('\x00' not in text,'Binary input is not text')
    if suffix=='.csv':
        reader=csv.DictReader(io.StringIO(text,newline=''))
        mapping=mapping or {'prompt':'prompt','answer':'answer','review':'review'}
        check(set(mapping).issubset({'prompt','answer','review','group','split','reviewer','pair','skill'}) and
            {'prompt','answer'}<=set(mapping) and set(mapping.values())<=set(reader.fieldnames or []),
            'Provide column mapping. Fields found: '+str(reader.fieldnames))
        text='\n'.join(json.dumps({k:r[v] for k,v in mapping.items()},ensure_ascii=False) for r in reader)
    return text,warnings

def render(r):
    if 'messages' in r:
        turns=r['messages']
        check(isinstance(turns,list) and len(turns)>=2 and len(turns)%2==0,'Need alternating user and assistant turns')
        for i,t in enumerate(turns):
            check(t['role']==('assistant' if i%2 else 'user') and isinstance(t['content'],str) and t['content'].strip(),'Invalid role or empty message')
        return '\n'.join(('Reggie: ' if i%2 else 'User: ')+t['content'] for i,t in enumerate(turns[:-1]))[6:],turns[-1]['content']
    if 'evidence' in r:
        ev=r['evidence']
        check(isinstance(ev,list) and all(isinstance(line,str) for line in ev),'Expected an evidence list')
        support=r.get('support_lines',[])
        check(all(type(i)==int and 1<=i<=len(ev) for i in support),'Invalid evidence citation')
        return '\n'.join(ev+[r['question']]),r['answer']
    return r.get('prompt',r.get('question')),r.get('answer',r.get('response'))

def pair_record(i,p,a,group,split,skill='answer',limit=256,**extra):
    check(isinstance(p,str) and p.strip() and isinstance(a,str) and a.strip(),'Missing prompt or answer')
    prefix='User: '+p+'\nReggie:'
    ids=TOK.encode(prefix+' '+a)
    if len(ids)>limit:return None
    start=len(TOK.encode(prefix,True,False))
    check(TOK.decode(ids[start:])[0]==' '+a,'Label shift')
    return dict(id=i,prompt=p,target=a,ids=ids,start=start,group=group,split=split,skill=skill,**extra)

def review_reference(r):
    p,a=render(r)
    return dict(id=stable(p),prompt=p)

def blind(lines,verdicts=None):
    rows=[json.loads(x) for x in lines.splitlines() if x.strip()]
    if verdicts is None:return [review_reference(r) for r in rows]
    decisions={}
    for obj in verdicts:
        check(obj['id'] not in decisions,'Conflicting reviewers')
        decisions[obj['id']]=obj
    result=[]
    for r in rows:
        p,a=render(r)
        decision=decisions.get(stable(p),{})
        approved=bool(decision.get('model') and decision.get('version') and decision.get('answer')==a and
            decision.get('support_lines',[])==r.get('support_lines',[]) and decision.get('model')!=r.get('author_model'))
        result.append(dict(r,review='ai-approved' if approved else 'pending',
                           reviewer=decision.get('model'),review_version=decision.get('version')))
    return result

def sources(payload):
    if not payload.get('files'):
        yield payload.get('name','lesson.txt'),payload.get('raw','').encode()
    else:
        check(len(payload['files'])<=64,'64 files at once')
        for f in payload['files']:
            yield f['name'],base64.b64decode(f['base64'],validate=True)
def extract(payload):
    out=[]
    for name,raw in sources(payload):
        text,warn=describe(raw,name,payload.get('mapping'))
        out.append(dict(name=name,sha256=sha(raw),bytes=len(raw),text=text,warnings=warn,private=bool(secret.search(text))))
    return out

def prepare(payload):
    limit=int(payload.get('length',256))
    check(32<=limit<=1024,'Context must be 32 to 1024')
    kind=payload['kind'];check(kind in ('pairs','prose'),'Invalid input mode')
    items=extract(payload)
    records=[];seen={};groups={};dropped=collections.Counter();alerts=[];hold=[];ngram={};by_pair={}
    count=0
    for src in items:
        text=src['text'];alerts.extend(src['warnings'])
        if src['private'] or payload.get('sensitive',False):
            dropped['private source']+=1;continue
        default=payload.get('split','train')
        if kind=='prose':
            rows=({'prompt':s,'group':src['sha256']} for s in re.split(r'\r?\n[ \t]*\r?\n',text) if s.strip())
        else:rows=(json.loads(x) for x in text.splitlines() if x.strip())
        for row in rows:
            count+=1
            check(count<=50000,'50,000 source rows per local release')
            check(isinstance(row,dict),'A JSONL line must be an object')
            p,a=render(row) if kind=='pairs' else (row['prompt'],'')
            check(isinstance(p,str) and p.strip() and isinstance(a,str),'Empty prompt or non-text label')
            if len(p)+len(a)>100000:raise ValueError('Split passages longer than 100,000 characters')
            split=row.get('split',default)
            check(split in ('train','feedback','dev','test'),'Invalid split')
            key=norm(p)
            group=str(row.get('family_id') or row.get('group') or row.get('source_id') or stable(key))
            pair=str(row.get('pair') or '')
            check(groups.setdefault(group,split)==split,'Family crosses splits: '+group)
            if pair:check(by_pair.setdefault(pair,split)==split,'Pair crosses splits')
            if key in seen:
                check(seen[key]==(split,a),'Duplicate crosses splits or labels disagree')
                dropped['duplicate']+=1;continue
            seen[key]=(split,a)
            words=key.split()
            for i in range(0,max(0,len(words)-11),4):
                fingerprint=hashlib.blake2b(' '.join(words[i:i+12]).encode(),digest_size=12).digest()
                previous=ngram.setdefault(fingerprint,split)
                if previous!=split:
                    alerts.append(f'12-word overlap across splits at record {count}. Review for leakage.')
                    break
            if split=='test':
                hold.append(stable(key));continue
            if kind=='pairs' and row.get('review') not in REVIEWS:
                dropped['unreviewed']+=1;continue
            if kind=='prose':
                ids=TOK.encode(p)
                for j in range(0,len(ids)-1,limit-1):
                    part=ids[j:j+limit]
                    records.append(dict(id=len(records),ids=part,start=1,group=group,split=split,skill='prose',
                        prompt='',target=TOK.decode(part[1:])[0],offset=j,source=src['sha256']))
            else:
                rec=pair_record(len(records),p,a,group,split,str(row.get('skill','answer')),limit,
                    source=src['sha256'],review=row.get('review'),reviewer=row.get('reviewer'),pair=pair,
                    support_lines=row.get('support_lines',[]),answerable=row.get('answerable',True))
                if rec:records.append(rec)
                else:dropped['oversize']+=1
    if hold:dropped['test excluded']=len(hold)
    provenance=[{k:v for k,v in x.items() if k!='text'} for x in items if not x['private']]
    check(sum(len(r['ids']) for r in records)<=3000000,'Split this release at 3 million tokens')
    return dict(kind=kind,rows=records,dropped=dict(dropped),alerts=list(dict.fromkeys(alerts))[:20],
                sources=provenance,held=hold,assignments={stable(k):v for k,v in groups.items()},
                policy={k:payload.get(k,'') for k in ['rights','language','author','origin','mapping','length','sensitive']},
                version=2,tokenizer=c.digest(c.VOCAB))

def freeze(payload,pack):
    check(payload.get('rights','').strip() and not payload.get('sensitive'),'Specify rights and exclude private data')
    check(not pack['alerts'] or payload.get('reviewed_warnings'),'Review the extraction and overlap warnings before saving')
    name=stable(pack);directory=c.DATA/'releases'/name
    directory.mkdir(parents=True,exist_ok=True)
    allowed={s['sha256'] for s in pack['sources']}
    for _,b in sources(payload):
        if sha(b) in allowed:
            p=directory/(sha(b)+'.source')
            if not p.exists():
                with p.open('xb') as f:f.write(b)
            check(c.digest(p)==sha(b),'Changed source')
    manifest=directory/'manifest.json'
    if not manifest.exists():c.atomic(manifest,dict(id=name,created=time.time(),pack=pack))
    check(stable(c.read(manifest)['pack'])==name,'Release changed')
    return name

