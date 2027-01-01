"""Project boundaries, split reservation and local authoring."""
from core import *
import core as c,intake
from filelock import FileLock
def reserve(payload,commit=False):
    """Persist exact and family reservations, never place test answers in training data."""
    identities={}
    for src in intake.extract(payload):
        if src['private'] or payload.get('sensitive'):continue
        if payload['kind']=='prose':
            records=[{'prompt':s,'group':src['sha256']} for s in re.split(r'\r?\n[ \t]*\r?\n',src['text']) if s.strip()]
        else:records=[json.loads(l) for l in src['text'].splitlines() if l.strip()]
        for r in records:
            split=r.get('split',payload.get('split','train'))
            prompt=intake.render(r)[0]
            for domain,id_ in [('prompt',intake.norm(prompt)),('family',r.get('family_id') or r.get('group') or r.get('source_id')),('pair',r.get('pair'))]:
                if id_:
                    h=intake.stable([domain,str(id_)])
                    check(identities.setdefault(h,split)==split,'Source family crosses splits')
    path=c.DATA/'splits.json'
    with FileLock(str(c.DATA/'splits.lock')):
        old=read(path) if path.exists() else {}
        for key,s in identities.items():check(old.setdefault(key,s)==s,'Prompt or family already reserved for another split')
        if commit:atomic(path,old)
    return len(identities)

def add_hold(payload):
    check(not payload.get('sensitive'),'Do not persist a sensitive source')
    items=intake.extract(payload);check(not any(x['private'] for x in items),'Sensitive source excluded')
    for x in items:
        if payload['kind']=='pairs':
            for row in x['text'].splitlines():
                if row.strip():check(json.loads(row).get('split','test')=='test','Held-out files cannot contain training rows')
    n=reserve(dict(payload,split='test'),True)
    for name,b in intake.sources(payload):
        d=c.DATA/'library'/'held'/intake.sha(b);d.mkdir(exist_ok=True,parents=True)
        if not (d/'source').exists():(d/'source').write_bytes(b)
        atomic(d/'meta.json',dict(name=name,at=time.time(),use='never train',digest=intake.sha(b)))
    return dict(excluded=n)
def ref_import(payload):
    items=intake.extract(payload)
    check(not payload.get('sensitive') and all(not s['private'] for s in items),'Private inputs are preview-only')
    for s,(_,raw) in zip(items,intake.sources(payload)):
        check(not s['warnings'] or payload.get('reviewed_warnings'),'Check the extracted PDF first')
        check(s['text'].strip(),'No text extracted')
        d=c.DATA/'library'/'documents'/s['sha256'];d.mkdir(exist_ok=True,parents=True)
        if not (d/'source').exists():(d/'source').write_bytes(raw)
        atomic(d/'meta.json',dict(name=s['name'],at=time.time(),rights=payload.get('rights'),origin=payload.get('origin'),digest=s['sha256']))
        c.note(s['name'],s['text'])
    return len(items)
def review_file(payload):
    items=intake.extract(payload)
    check(len(items)==1 and not items[0]['private'] and not payload.get('sensitive'),'Use one non-private JSONL file')
    verdicts=payload.get('verdicts')
    lines=intake.blind(items[0]['text'],verdicts)
    dst=c.DATA/'library'/'review';dst.mkdir(exist_ok=True,parents=True)
    name=('screened-' if verdicts is not None else 'blind-')+uuid.uuid4().hex[:12]+'.jsonl'
    (dst/name).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in lines),encoding='utf8')
    return dict(path=str(dst/name),count=len(lines),approved=sum(row.get('review')=='ai-approved' for row in lines))

