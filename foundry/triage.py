"""CPU review queue for unlabeled measurement examples. No training, uploads or writes."""
import json,threading,re
import core as c,intake,reggie_runner as rr
from core import check
names=['sequence-631','sequence-632','sequence-633']
lock=threading.Lock()

def parse(raw):
    check(isinstance(raw,str) and 0<len(raw.encode('utf-8'))<=512*1024,'Use a local sample up to 512 KiB.')
    check(not intake.secret.search(raw),'Remove potential secrets or contact information.')
    blocks=re.split(r'\n[ \t]*\n+',raw.lstrip('\ufeff').strip().replace('\r\n','\n'))
    rows=[]
    if blocks[0].startswith('{'):
        for i,line in enumerate(raw.lstrip('\ufeff').splitlines(),1):
            if not line.strip():continue
            try:r=json.loads(line)
            except ValueError:raise ValueError(f'Check JSON on line {i}.') from None
            check(isinstance(r,dict) and set(r)=={'evidence','question'},'Use only evidence and question. Omit answers, labels and private tests.')
            rows.append(r)
    else:
        for block in blocks:
            lines=[s.strip() for s in block.splitlines() if s.strip()]
            check(len(lines)>1,'Each block needs notes and a final question.')
            rows.append(dict(evidence=lines[:-1],question=lines[-1]))
    check(1<=len(rows)<=128,'Review 1 to 128 questions at a time.')
    return rows

def rank(rows):
    import torch,writer as w
    unique={}
    for i,row in enumerate(rows):
        # Rebuild the input record so targets and evaluation metadata cannot influence order.
        r=dict(evidence=row['evidence'],question=row['question'])
        w.encode(r,True,5,True)
        check(all(x==x.strip() and '\n' not in x and '\r' not in x and not intake.secret.search(x)
                  for x in [*r['evidence'],r['question']]),'Use clean single lines without private data.')
        key=intake.stable([' '.join(x.split()) for x in [*r['evidence'],r['question']]])
        unique.setdefault(key,dict(**r,key=key,index=i))
    batch=list(unique.values())
    check(0<len(batch)<=1024,'Empty or excessive sample')
    check(lock.acquire(False),'Another sample is running.')
    try:
        with torch.inference_mode():
            torch.set_num_threads(2)
            for name in names:
                model=w.load_model(rr.resolve(name))
                predictions=w.generate(model,batch,True)
                for r,out in zip(batch,predictions):
                    r.setdefault('predictions',[]).append(dict(reply=out['reply'],stop=out['stop']))
                if name==names[1]:
                    reversed_rows=[dict(evidence=r['evidence'][::-1],question=r['question']) for r in batch]
                    for r,out,base in zip(batch,w.generate(model,reversed_rows,True),predictions):
                        r['order_change']=(base['reply'],base['stop'])!=(out['reply'],out['stop'])
    finally:lock.release()
    by_notes={}
    for r in batch:
        key=(tuple(r['evidence']),r['predictions'][1]['reply'])
        by_notes[key]=by_notes.get(key,0)+1
    for r in batch:
        base=r['predictions'][1]['reply']
        warnings=[]
        if by_notes[(tuple(r['evidence']),base)]>1:warnings.append('Different questions, same reply')
        if base=='Unknown.':
            if any(t in r['question'].split() or t in w.tokens(r['question'],True) for l in r['evidence'] for t in w.tokens(l,True)
                   if t.istitle() and len(t)>1 and t not in ('The','For','What','How','In','When','Which','That','Did')):
                warnings.append('Withheld despite a shared name')
        else:
            value=base.partition(' recorded ')[2].rstrip('.')
            if not value or not any(value in line for line in r['evidence']):warnings.append('Check value and unit')
        r['distinct']=len({(o['reply'],o['stop']) for o in r['predictions']})
        r['risk']=2*(r['distinct']-1)+int(r['order_change'])+3*len(warnings)
        if r['distinct']>1:warnings.append('Writers disagree')
        if r['order_change']:warnings.append('Order changes reply')
        r['warnings']=warnings
    # One in five review slots samples unflagged items, while those remain.
    flagged=sorted((r for r in batch if r['risk']),key=lambda r:(-r['risk'],r['key']),reverse=True)
    control=sorted((r for r in batch if not r['risk']),key=lambda r:r['key'],reverse=True)
    n=len(flagged);out=[]
    while flagged or control:
        check_control=bool(control) and (len(out)%5==4 or not flagged)
        out.append((control if check_control else flagged).pop())
    return dict(rows=out,flagged=n,duplicates=len(rows)-len(batch),models=names)

def audit():
    data=c.read(c.ROOT/'evidence/curriculum-raw.json')
    report={}
    for k,rows in data['cases'].items():
        result=rank(rows)
        truth={}
        for r in rows:
            k2=tuple([*r['evidence'],r['question']])
            assert truth.setdefault(k2,r['target'])==r['target']
        count=len(result['rows'])
        def wrong(r):
            a=r['predictions'][1]
            return a['stop']!='eos' or a['reply']!=rows[r['index']]['target']
        n=count//4
        errors=sum(map(wrong,result['rows']))
        report[k]=dict(rows=count,duplicates=len(rows)-count,errors=errors,flagged=result['flagged'],budget=n,
            found=sum(map(wrong,result['rows'][:n])),uniform_expected=round(n*errors/count,3),
            missed_by_flags=sum(wrong(r) for r in result['rows'] if not r['risk']),
            unanimous_errors=sum(wrong(r) for r in result['rows'] if r['distinct']==1),
            raw_equal=all([p['reply'],p['stop']]==data['outputs']['paired-'+str(s)][k][r['index']]
                    for r in result['rows'] for p,s in zip(r['predictions'],(631,632,633))))
    return report
if __name__=='__main__':print(json.dumps(audit(),indent=2))
