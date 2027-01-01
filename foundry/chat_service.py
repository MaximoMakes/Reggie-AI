"""Local conversation storage, explicit corrections and a streamed desktop transport."""
import json,threading,time,re
from pathlib import Path
import core as c,intake,reggie_runner as runner
from core import check
guard=threading.Lock()
requests={}
def init():
    with c.db() as db:
        db.execute('CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, name TEXT, model TEXT, changed REAL, version INTEGER, items TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS corrections(id TEXT PRIMARY KEY, kind TEXT, created REAL, row TEXT)')
def summary():
    with c.db() as db:
        chats=[dict(id=i,title=t,model=m,changed=a,version=v) for i,t,m,a,v in db.execute(
            '''SELECT id,name,model,changed,version FROM conversations
               WHERE instr(items, '"surface": "conversation"')=0 ORDER BY changed DESC''')]
        counts=dict(db.execute('SELECT kind,COUNT(*) FROM corrections GROUP BY kind'))
    return dict(chats=chats,models=runner.available(),preferences=preferences(),counts=counts,loaded=runner.ENGINE.key[0] if runner.ENGINE.key else None,
                has_fg4=runner.fg4_native.FG4_WORK.is_dir(),training=runner.fg4_native.occupied())

def read(key):
    with c.db() as db:
        r=db.execute('SELECT name,model,changed,version,items FROM conversations WHERE id=?',(key,)).fetchone()
    check(r is not None,'Conversation unavailable. Open a new chat.')
    return dict(id=key,title=r[0],model=r[1],changed=r[2],version=r[3],items=json.loads(r[4]))

def lab_read(key):
    thread=read(key)
    check(not any(m.get('meta',{}).get('surface')=='conversation' for m in thread['items']),'Open this conversation in Reggie Chat.')
    return thread

def store(thread):
    version=thread['version']
    items=json.dumps(thread['items'],ensure_ascii=False,allow_nan=False)
    now=time.time()
    with c.db() as db:
        if version==0:
            db.execute('INSERT INTO conversations VALUES (?,?,?,?,?,?)',(thread['id'],thread['title'],thread['model'],now,1,items))
        else:
            updated=db.execute('UPDATE conversations SET name=?,model=?,changed=?,version=version+1,items=? WHERE id=? AND version=?',
                (thread['title'],thread['model'],now,items,thread['id'],version))
            check(updated.rowcount==1,'History changed in another tab. Reopen it to continue.')
    return dict(thread,version=version+1,changed=now)

def msgs(thread):
    result=[]
    for m in thread['items']:
        notes=m.get('notes','')
        result.append(dict(role=m['role'],content=(notes+'\n' if notes else '')+m['content']))
    return result

def export_examples(kind):
    check(kind in ('writer','FG3','FG4','reader'),'Unknown data type')
    with c.db() as db:
        return [json.loads(r[0]) for r in db.execute('SELECT row FROM corrections WHERE kind=? ORDER BY created',(kind,))]
def correct(a):
    import practice
    thread=lab_read(a['id']);index=a['at']
    check(type(index)==int and 0<index<len(thread['items']) and thread['items'][index]['role']=='assistant','Choose an assistant reply')
    item=thread['items'][index];kind=item['meta']['kind']
    check(a.get('checked') is True,'Review the corrected answer and confirm permission first')
    answer=a.get('answer','').strip()
    check(0<len(answer)<=4096,'Supply the corrected answer')
    source=msgs(thread)[:index]
    row=dict(answer=answer,review='human-approved',split='train',origin='local correction',source_model=item['meta']['sha256'])
    if kind=='writer':
        lines,q=runner.fields(source);row.update(evidence=lines,question=q)
        if item['meta'].get('network')=='reader':kind='reader'
        practice.prepare(dict(kind='custom',source=('reader-7' if item['meta'].get('revision')==7 else 'reader-631') if kind=='reader' else 'context-631',
            raw=json.dumps(row),origin='local correction',rights='user confirmed'))
    else:
        import projects
        # A reviewed answer belongs to the user's final request. Do not train on the model's earlier guesses.
        row.update(prompt=source[-1]['content'])
        projects.reserve(dict(kind='pairs',raw=json.dumps(row)))
    check(not intake.secret.search(json.dumps(row,ensure_ascii=False)),'Remove possible private data')
    key=intake.stable([kind,intake.norm(intake.render(row)[0])])
    with c.db() as db:
        old=db.execute('SELECT row FROM corrections WHERE id=?',(key,)).fetchone()
        if old:
            check(json.loads(old[0])['answer']==answer,'A different correction exists. Review the exported examples.')
            return dict(duplicate=True)
        db.execute('INSERT INTO corrections VALUES (?,?,?,?)',(key,kind,time.time(),json.dumps(row,ensure_ascii=False)))
    return dict(duplicate=False)

def compare_writers(a):
    import writer,torch
    left=a.get('left');right=a.get('right')
    bundle=runner.bundle()
    check(left in bundle and right in bundle and left!=right,'Choose two different included writers.')
    row=dict(evidence=[v.strip() for v in a['notes'].splitlines() if v.strip()],question=a['question'].strip())
    check(row['question'] and '\n' not in row['question'],'Enter one question.')
    writer.encode(row,True)
    results=[]
    torch.set_num_threads(2)
    for k in (left,right):
        model=writer.load_model(runner.resolve(k))
        raw=writer.generate(model,[row],True)[0]
        results.append(dict(id=k,reply=raw['reply'],stop=raw['stop'],copied_lines=raw.get('copied_lines'),sha256=bundle[k]))
    return results

def preferences(p=None):
    with c.db() as db:
        if p is not None:
            check(isinstance(p,dict) and set(p)=={'model','light'} and isinstance(p['model'],str)
                  and len(p['model'])<=80 and type(p['light'])==bool,'Check chat preferences')
            db.execute('INSERT OR REPLACE INTO settings(name,val) VALUES (?,?)',('chat:preferences',json.dumps(p)))
        row=db.execute('SELECT val FROM settings WHERE name=?',('chat:preferences',)).fetchone()
        return json.loads(row[0]) if row else {}

def action(a):
    init()
    op=a['op'];key=a.get('id')
    if op in ('chat_size','chat_pack'):
        import smaller
        return smaller.action(a)
    if op=='chat_release':
        report=c.read(c.ROOT/'evidence/binding.json')
        field=c.read(c.ROOT/'evidence/binding-raw.json')
        comp=report['compare']
        return dict(scores=comp,bench=c.read(c.ROOT/'evidence/speed-15.json'),
            samples=[dict(notes=r['evidence'],question=r['question'],target=r['target'],novel=i in comp['after']['indices'],
                          old=field['outputs']['reader-631']['after'][i][0],new=field['outputs']['reader-7']['after'][i][0]) for i,r in enumerate(field['field'])])
    if op=='chat_health':
        import diagnostics
        return diagnostics.check(a.get('full',False))
    if op=='chat_compare':return compare_writers(a)
    if op=='chat_prefs':return preferences(a.get('settings'))
    if op=='chat_reader_results':
        report=c.read(c.ROOT/'evidence/reader-results.json')
        field=c.read(c.ROOT/'evidence/reader-field.json')
        keep=field['novel_indices']
        ids={'sequence-632':'sequence-632','linked-631':'reader-631'}
        novel=report['novel']
        novel['field']=dict(rows=keep,scores={alias:field['models'][key]['novel'] for alias,key in ids.items()})
        for alias,key in ids.items():
            report['results'][alias]['field']=field['models'][key]['scores']
        return dict(results={key:report['results'][key] for key in ids},novel=novel,
                    samples=[dict(notes=r['evidence'],question=r['question'],target=r['target'],novel=i in keep,
                        old=field['models']['sequence-632']['predictions'][i]['reply'],
                        new=field['models']['reader-631']['predictions'][i]['reply']) for i,r in enumerate(field['inputs'])])
    if op=='chat_queue':
        import triage
        return triage.rank(triage.parse(a.get('raw')))
    if op=='chat_list':return summary()
    if op=='chat_open':return lab_read(key)
    if op=='chat_register':return runner.register(a['path'])
    if op=='chat_unload':
        check(runner.ENGINE.release(),'Wait for the active reply');return True
    if op=='chat_stop':
        with guard:
            if key in requests:requests[key].set()
        return True
    if op=='chat_correct':return correct(a)
    if op=='chat_examples':return export_examples(a['kind'])
    if op=='chat_research':return c.read(c.ROOT/'evidence/curriculum.json')
    if op=='chat_rename':
        t=lab_read(key);title=a['title'].strip()
        check(0<len(title)<=100 and t['version']==a['version'],'Check the title or reload this chat')
        return store(dict(t,title=title))
    if op=='chat_delete':
        lab_read(key)
        return remove(key,a['version'],a.get('confirm'))
    raise ValueError('Unknown chat action')

def remove(key,version,confirmed):
    check(confirmed is True,'Confirm removal')
    with c.db() as db:
        q=db.execute('DELETE FROM conversations WHERE id=? AND version=?',(key,version))
        check(q.rowcount==1,'Reload this conversation first')
    return True

def events(a):
    init()
    rid=a.get('request')
    check(isinstance(rid,str) and re.fullmatch('[a-zA-Z0-9-]{12,65}',rid),'Invalid request ID')
    stop=threading.Event()
    with guard:
        check(rid not in requests,'Duplicate request')
        requests[rid]=stop
    try:
        question=a['question'].strip();notes=a.get('notes','').strip()
        check(question and len(question)+len(notes)<16000,'Use a shorter message or attachment')
        key=a.get('id')
        if key:
            thread=lab_read(key)
            check(a.get('version')==thread['version'],'Chat changed in another tab. Reopen it to continue.')
        else:
            thread=dict(id=c.uuid.uuid4().hex,title=question.splitlines()[-1][:70],version=0,items=[])
        if 'branch' in a:
            j=a['branch']
            check(type(j)==int and 0<=j<len(thread['items']) and j%2==0,'Choose a user message')
            thread=dict(id=c.uuid.uuid4().hex,title=('Fork · '+thread['title'])[:95],version=0,items=thread['items'][:j])
        thread['model']=a['model']
        thread['items'].append(dict(role='user',content=question,notes=notes))
        config={k:a[k] for k in ('model','device','temperature','seed','max_tokens','top_k') if k in a}
        config['messages']=msgs(thread)
        if notes:config['fg4_notes']=notes
        chunks=[];result=None
        source=runner.ENGINE.stream(config,stop)
        try:
            for event in source:
                if 'delta' in event:
                    chunks.append(event['delta']);yield event
                else:result=event['done']
        finally:source.close()
        check(result is not None,'No model result')
        result['surface']='lab'
        thread['items'].append(dict(role='assistant',content=''.join(chunks),meta=result))
        if a.get('temporary') is True:
            thread['id']=None;thread['version']=0
        else:thread=store(thread)
        yield dict(thread=thread)
    finally:
        with guard:requests.pop(rid,None)

def stream(handler,a,producer=events):
    handler.send_response(200)
    handler.send_header('Content-Type','application/x-ndjson; charset=utf-8')
    handler.send_header('Cache-Control','no-store');handler.send_header('Connection','close')
    handler.end_headers()
    def write(x):
        handler.wfile.write((json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n').encode());handler.wfile.flush()
    try:
        stream=producer(a)
        try:
            for event in stream:write(event)
        finally:stream.close()
    except (ConnectionError,BrokenPipeError):pass
    except Exception as exc:
        try:write(dict(error=str(exc)[:420]))
        except OSError:pass

