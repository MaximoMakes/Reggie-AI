"""Writer lessons. Confirm a digest-bound preview before a local worker trains a copy."""
import base64,collections,functools,json,os,re,shutil,subprocess,sys,tempfile,time
from pathlib import Path
from filelock import FileLock,Timeout
import core as c, jobs, intake, practice_data as data
from core import check

LAB=c.ROOT/'writers'
ACTIVE=('starting','preparing','training','evaluating')
MODES=('course','custom')
def directory(key):
    check(isinstance(key,str) and re.fullmatch('lesson-[0-9a-f]{12}',key),'Unknown writer lesson')
    root=c.DATA/'writer-runs'
    p=root/key
    check(p.resolve()==p and p.is_dir(),'Missing writer lesson')
    return p

def source_file(key):
    if key=='reader-7':
        path=LAB/'reader-7.reggie'
        check(c.digest(path)==c.read(LAB/'binding.json')[key],'Starting Reader 7 changed')
        return path
    if isinstance(key,str) and re.fullmatch('reader-63[123]',key):
        path=LAB/(key+'.reggie')
        check(c.digest(path)==c.read(LAB/'readers.json')[key],'Starting reader changed')
        return path
    check(isinstance(key,str) and re.fullmatch(r'(?:context|token)-63[123]',key),'Select a bundled writer')
    file=LAB/(key+'.reggie')
    expected=c.read(LAB/'results.json')['results'][key]['sha256']
    check(c.digest(file)==expected,'Starting writer has changed')
    return file

def notes_key(row):
    return intake.stable(sorted(intake.norm(s) for s in row['evidence']))

def prompt(row):
    return intake.norm('\n'.join([*row['evidence'],row['question']]))

@functools.lru_cache(maxsize=1)
def standard():
    import writer,writer_stress,practice_probe
    replay=writer.build_examples('train',1200)
    tests=dict(revisions=data.cases(True),transfer=practice_probe.rows(),previous=writer.final_set(),stress=writer_stress.examples())
    protected=writer.transfer_set()+writer_stress.unit_cases()
    protected+=writer.build_examples('dev',100)+writer.build_examples('challenge',100)
    protected+=sum(tests.values(),[])
    protected+=c.read(c.ROOT/'evidence/curriculum-raw.json')['cases']['new']
    import triage_probe
    protected+=triage_probe.cases()
    import reader_audit,reader_data
    protected+=reader_audit.cases()+reader_data.build(True)
    audit_rows=c.read(c.ROOT/'evidence/reader-raw.json')['inputs']
    protected+=audit_rows['challenge']+audit_rows['explained']
    protected+=c.read(c.ROOT/'evidence/reader-field.json')['inputs']
    import binding_data,field15
    protected+=binding_data.cases(True)+binding_data.missing(True)+field15.questions()
    return replay,tests,set(map(prompt,protected)),set(map(notes_key,protected))

def normalize(row,phrases,mixed=False):
    import writer
    check(isinstance(row,dict) and 'evidence' in row and 'question' in row,'Supply evidence, question and answer')
    check(not any(k in row for k in ('prompt','messages')),'Use one evidence list and question')
    check(row.get('review') in intake.REVIEWS,'Check the label first. Expected ai-approved or human-approved')
    check(row.get('split','train') in ('train','dev'),'Use train or dev. Keep sealed and test data outside the lab')
    check(not row.get('sensitive',False),'Private row excluded')
    answer=row.get('answer',row.get('target'))
    check(isinstance(answer,str) and answer.strip() and answer==row.get('target',answer),'Missing or inconsistent answer')
    r=dict(evidence=row['evidence'],question=row['question'],target=answer,split=row.get('split','train'),
           skill=str(row.get('skill','custom')),review=row['review'])
    check(isinstance(r['question'],str) and isinstance(r['evidence'],list) and all(isinstance(s,str) for s in r['evidence']),'Expected text and an evidence array')
    check(all(s and s.strip()==s and '\n' not in s and '\r' not in s for s in [r['question'],*r['evidence']]),'One trimmed line per record')
    if 'answer' not in row:row=dict(row,answer=answer)
    intake.render(row)
    if 'support_lines' in row:r['support_lines']=row['support_lines']
    if 'pair' in row:
        check(type(row['pair']) in (int,str) and 0<len(str(row['pair']).strip())<=100,'Invalid pair ID')
        r['pair']=str(row['pair'])
    for field in ('reviewer','review_version','author_model'):
        if row.get(field):r[field]=str(row[field])[:150]
    group=row.get('family_id') or row.get('group') or row.get('source_id')
    if group:
        check(type(group) in (int,str) and 0<len(str(group).strip())<=160,'Use a short family ID')
        r['family_id']=str(group)
    # Match whole evidence tokens, preventing 3.1 from passing as a substring of 13.10.
    if mixed and answer!='Unknown.' and ' recorded ' not in answer:
        import reader
        tokens=reader.split(answer)
        check(2<=len(tokens)<=10 and tokens[-1]=='.' and writer.unpack(tokens)==answer,'Use a short source phrase with a final period.')
        check(not any(writer.NUM.match(t) for t in tokens),'Use Name recorded 12.50 mV. for measurements.')
        chosen=r.get('support_lines') or list(range(1,len(r['evidence'])+1))
        def present(line):
            words=reader.split(line)
            return any(words[i:i+len(tokens)-1]==tokens[:-1] for i in range(len(words)-len(tokens)+2))
        check(any(present(r['evidence'][i-1]) for i in chosen),'The answer must appear as a continuous phrase in the evidence.')
    elif answer!='Unknown.':
        parts=writer.pieces(answer,True,phrases)
        check(writer.unpack(parts)==answer and 5<=len(parts)<=8 and parts[-4]=='recorded' and parts[-1]=='.'
            and re.fullmatch(r'[+-]?\d+(?:\.\d+)?',parts[-3]) and any(v.isalpha() for v in parts[-2]),
            'Use Name recorded 12.50 mV. or Unknown.')
        def contains(seq,pattern):return any(seq[j:j+len(pattern)]==pattern for j in range(len(seq)-len(pattern)+1))
        sources=[writer.pieces(line,True,phrases) for line in r['evidence']]
        chosen=r.get('support_lines') or list(range(1,len(sources)+1))
        check(any(contains(sources[i-1],parts[-3:-1]) for i in chosen),'Exact number and unit missing from the evidence or cited lines')
        check(any(contains(line,parts[:-4]) for line in sources),'Name missing from the evidence')
    if mixed:
        import reader
        reader.encode(r,True,'clauses' if mixed=='reader-7' else 'focus')
    else:writer.encode(r,True,True,phrases)
    return r

def parse_custom(raw,phrases=True,mixed=False):
    check(isinstance(raw,str) and 0<len(raw.encode('utf-8'))<=512*1024,'Paste a lesson up to 512 KiB')
    check(not intake.secret.search(raw),'Remove possible private data')
    seen=set();out=[];pairs=collections.defaultdict(list)
    for i,line in enumerate(raw.lstrip('\ufeff').splitlines(),1):
        if not line.strip():continue
        try:
            check(len(out)<1000,'Maximum 1,000 examples')
            original=json.loads(line)
            check(not intake.secret.search(json.dumps(original,ensure_ascii=False)),'Possible private data')
            r=normalize(original,phrases,mixed);key=prompt(r)
            check(key not in seen,'Duplicate or conflicting prompt')
            seen.add(key)
            if 'pair' in r:pairs[r['pair']].append(r)
            out.append(r)
        except (ValueError,KeyError,TypeError,AttributeError) as exc:raise ValueError(f'Row {i} · {exc}') from None
    for pair,rows in pairs.items():
        check(len(rows)==2 and len({(r['split'],r['skill']) for r in rows})==1,'Pair requires two rows in one split and skill · '+pair)
    check(any(r['split']=='train' for r in out),'At least one training example is required')
    return out

def reserve(rows,commit=False):
    # Use the same identities and project lock as Data Studio.
    book={}
    for r in rows:
        ids=[('prompt',prompt(r)),('writer-notes',notes_key(r)),('family',r.get('family_id')),('pair',r.get('pair'))]
        for kind,value in ids:
            if value is None:continue
            key=intake.stable([kind,str(value)])
            check(book.setdefault(key,r['split'])==r['split'],'Prompt, pair or family crosses splits')
    file=c.DATA/'splits.json'
    with FileLock(str(c.DATA/'splits.lock'),timeout=5):
        old=c.read(file) if file.exists() else {}
        for k,v in book.items():
            check(old.setdefault(k,v)==v,'A prompt or family is already reserved in another split')
        if commit:c.atomic(file,old)

def prepare(a):
    kind=a.get('kind','course');source=a.get('source','context-631')
    check(kind in MODES,'Unknown lesson type')
    seed=a.get('seed',631);steps=a.get('steps',240);device=a.get('device','cpu')
    check(type(seed)==int and 0<=seed<=2147483647,'Choose a nonnegative 32-bit seed')
    check(type(steps)==int and 1<=steps<=600,'Use 1 to 600 updates')
    check(device in ('cpu','cuda') and not (device=='cuda' and os.getenv('FOUNDRY_DEVICE')=='cpu'),'Choose an available device')
    mixed=isinstance(source,str) and source.startswith('reader-')
    check(not mixed or kind=='custom','Choose My examples to adapt a reader.')
    broadcast=a.get('broadcast',True)
    expanded=a.get('expanded',True);protect=a.get('protect',kind=='course');phrases=a.get('phrases',True)
    check(all(type(b)==bool for b in [expanded,protect,phrases,broadcast]),'Choose valid writer options')
    check(not protect or kind=='course','Custom lessons need the tuned network for every reply')
    if mixed:expanded,phrases,broadcast=True,True,False
    if kind=='custom':
        check(not a.get('sensitive') and all(isinstance(a.get(k),str) and 0<len(a[k].strip())<=200 for k in ('origin','rights')),'Describe the source and permission')
        check(not intake.secret.search(a['origin']+' '+a['rights']),'Remove private information from source details')
        records=parse_custom(a.get('raw'),phrases,source if mixed else False)
        rows=[r for r in records if r['split']=='train'];custom=[r for r in records if r['split']=='dev']
        origin=a['origin'].strip();rights=a['rights'].strip()
    else:
        rows=data.cases();custom=[]
        origin='Foundry synthetic readings · course 1';rights='Procedural training examples'
    replay,suites,protected,held_notes=standard()
    check(not protected.intersection(map(prompt,rows)),'A public evaluation prompt cannot enter training')
    check(not held_notes.intersection(map(notes_key,rows)),'Public evaluation notes are reserved even after reordering')
    check(not set(map(prompt,custom)).intersection(map(prompt,replay)),'A development prompt is part of rehearsal')
    check(not protected.intersection(map(prompt,custom)),'A custom check duplicates a public prompt')
    # Practice pairs use local numeric indices. Reserve only custom family IDs globally.
    reservations=[dict(evidence=r['evidence'],question=r['question'],split='train') for r in replay]
    reservations+=rows+custom if kind=='custom' else [dict(evidence=r['evidence'],question=r['question'],split='train') for r in rows]
    for items in suites.values():reservations.extend(dict(evidence=r['evidence'],question=r['question'],split='dev') for r in items)
    reserve(reservations)
    tests=dict(suites)
    if mixed:
        import reader_data,reader_audit
        tests['fresh']=reader_data.build(True)
        tests['manual']=reader_audit.cases()
        if source=='reader-7':
            import binding_data,field15
            tests['binding']=binding_data.cases(True)
            tests['missing']=binding_data.missing(True)
            tests['after']=field15.questions()
    if custom:tests['custom']=custom
    plan=dict(kind=kind,source=source,parent_sha256=c.digest(source_file(source)),device=device,steps=steps,seed=seed,
              broadcast=broadcast and expanded,expanded=expanded,protect=protect,phrases=phrases,origin=origin,rights=rights,training_rows=len(rows),
              custom_dev=len(custom),batch=32,lr=.00015 if mixed else .0015,replay_sha256=intake.stable(replay))
    lesson=dict(plan=plan,rows=rows,tests=tests)
    return lesson,reservations

def view(lesson):
    rows=lesson['rows']
    return dict(plan=lesson['plan'],fingerprint=intake.stable(lesson),sample=rows[:2],
        checks={k:len(v) for k,v in lesson['tests'].items()},holds=sum(r['target']=='Unknown.' for r in rows),
        labels=len(set(r['target'] for r in rows)),skills=dict(collections.Counter(r['skill'] for r in rows)))


def info(folder):
    s=c.read(folder/'status.json')
    if s['state'] in ACTIVE:
        try:
            with FileLock(str(folder/'running.lock'),timeout=0):
                # Leave time for the child to start. Check state again after locking.
                s=c.read(folder/'status.json')
                if s['state'] in ACTIVE and (s['state']!='starting' or time.time()-s['created']>45):
                    s.update(state='interrupted',error='Worker exited. Retry as a new copy using the saved settings.')
        except Timeout:pass
    if s['state']=='complete' and not (folder/'candidate.reggie').is_file():s['state']='report only'
    if s['id']!=folder.name:raise ValueError('Writer lesson ID mismatch')
    return s

def history():
    results=[]
    for item in (c.DATA/'writer-runs').glob('lesson-*/status.json'):
        try:results.append(info(directory(item.parent.name)))
        except (OSError,ValueError,KeyError):continue
    return sorted(results,key=lambda x:x['created'],reverse=True)

def start(a):
    import queue_runner as q
    check(a.get('confirm') is True,'Preview and explicitly confirm training')
    lesson,reservations=prepare(a)
    preview=view(lesson)
    check(a.get('fingerprint')==preview['fingerprint'],'Settings or data changed. Preview again')
    root=c.DATA/'writer-runs';root.mkdir(exist_ok=True,parents=True)
    check(root.resolve()==root,'Invalid writer folder')
    with FileLock(str(root/'submission.lock'),timeout=5):
        check(not any(s['state'] in ACTIVE for s in history()),'A writer lesson is already in progress')
        check(not q.busy() and not q.queue(),'Wait for the training queue to finish')
        check(shutil.disk_usage(root).free>96*1024**2,'Reserve at least 96 MiB for this lesson')
        key='lesson-'+c.uuid.uuid4().hex[:12]
        folder=root/key
        status=dict(id=key,state='starting',step=0,created=time.time(),plan=lesson['plan'],fingerprint=preview['fingerprint'])
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            staged=Path(scratch)/key;staged.mkdir()
            c.atomic(staged/'lesson.json',lesson);c.atomic(staged/'status.json',status)
            reserve(reservations,True)
            staged.rename(folder)
        try:
            with (folder/'worker.log').open('ab') as log:
                subprocess.Popen([sys.executable,'-B','-X','utf8',str(c.ROOT/'practice.py'),key],
                    cwd=c.ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=os.name!='nt',
                    env=dict(os.environ,FOUNDRY_HOME=str(c.DATA)),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except Exception:
            c.atomic(folder/'status.json',dict(status,state='error',error='Could not start worker'))
            raise
    return status

class Stopped(Exception):pass
def worker(key):
    folder=directory(key)
    with FileLock(str(folder/'running.lock'),timeout=0):
        state=c.read(folder/'status.json')
        check(state['state']=='starting','This lesson has already started')
        def update(stage,step,trace):
            if (folder/'STOP').exists():raise Stopped()
            state.update(state=stage,step=step,trace=trace,updated=time.time())
            c.atomic(folder/'status.json',state)
        try:
            with jobs.global_lock(1):
                update('preparing',0,[])
                lesson=c.read(folder/'lesson.json')
                check(intake.stable(lesson)==state['fingerprint'] and state['plan']==lesson['plan'],'Lesson changed after confirmation')
                plan=lesson['plan']
                import practice_train,writer
                check(plan['replay_sha256']==intake.stable(writer.build_examples('train',1200)),'Rehearsal examples changed')
                if plan['device']=='cuda':
                    from train2 import validate_free
                    check(writer.torch.cuda.is_available(),'CUDA unavailable. Choose CPU and retry')
                    validate_free()
                src=source_file(plan['source'])
                check(c.digest(src)==plan['parent_sha256'],'Parent changed')
                dest=folder/'trained.tmp'
                result=practice_train.run(plan,src,lesson['rows'],lesson['tests'],dest,update)
                if (folder/'STOP').exists():raise Stopped()
                c.atomic(folder/'report.json',result)
                dest.rename(folder/'candidate.reggie')
                state.update(state='complete',sha256=result['sha256'],report_sha256=c.digest(folder/'report.json'),
                             seconds=result['train_seconds'],finished=time.time())
                c.atomic(folder/'status.json',state)
        except Stopped:
            c.atomic(folder/'status.json',dict(state,state='stopped',finished=time.time()))
        except Exception as exc:
            msg='Training resources busy. Retry later.' if isinstance(exc,Timeout) else str(exc)[:400]
            c.atomic(folder/'status.json',dict(state,state='error',error=msg,finished=time.time()))
            raise
        finally:(folder/'trained.tmp').unlink(missing_ok=True)

def demos():
    return c.read(LAB/'editions.json')

def demo(key):
    return next((s for s in demos() if s['id']==key),None)

def report(key):
    built=demo(key)
    if built:
        path=LAB/(key+'.json')
        check(c.digest(path)==built['report_sha256'],'Bundled report changed')
        return c.read(path)
    folder=directory(key)
    s=info(folder)
    path=folder/'report.json'
    check(s['state'] in ('complete','report only') and path.is_file(),'Report is not ready')
    check(c.digest(path)==s['report_sha256'],'Report integrity check failed')
    return c.read(path)

def candidate(key):
    built=demo(key)
    if built:
        path=LAB/(key+'.reggie')
        check(c.digest(path)==built['sha256'],'Bundled writer checksum failed')
        return path,built['sha256']
    folder=directory(key)
    s=info(folder)
    check(s['state']=='complete','Candidate unavailable. Use a backup with model files')
    path=folder/'candidate.reggie'
    check(path.resolve()==path and c.digest(path)==s['sha256'],'Writer checksum failed')
    return path,s['sha256']

def request(a):
    op=a['op'];key=a.get('id')
    if op=='practice_preview':return view(prepare(a)[0])
    if op=='practice_train':return start(a)
    if op=='practice_list':return history()+demos()
    if op=='practice_report':return report(key)
    if op=='practice_cancel':
        folder=directory(key)
        check(info(folder)['state'] in ACTIVE,'Lesson has already stopped')
        (folder/'STOP').touch()
        return True
    if op=='practice_recipe':
        built=demo(key)
        if built:return built['plan']
        folder=directory(key)
        lesson=c.read(folder/'lesson.json')
        check(intake.stable(lesson)==info(folder)['fingerprint'],'Lesson checksum failed')
        a=dict(lesson['plan'])
        if a['kind']=='custom':
            a['raw']='\n'.join(json.dumps(dict(row,answer=row['target']),ensure_ascii=False)
                                for row in lesson['rows']+lesson['tests'].get('custom',[]))
        return a
    if op=='practice_download':
        path,digest=candidate(key)
        check(path.stat().st_size<=4*1024*1024,'Unexpected writer size')
        content=path.read_bytes()
        check(intake.sha(content)==digest,'Export changed during read')
        return dict(sha256=digest,bytes=base64.b64encode(content).decode('ascii'))
    raise ValueError('Unknown writer action')

if __name__=='__main__':worker(sys.argv[1])

