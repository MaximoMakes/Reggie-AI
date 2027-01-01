"""Language-only interface. A local message is the complete input. No tools, retrieval or training."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,os,re,threading
import core as c, jobs, reggie, reggie_runner as runner, chat_service as chats
from core import check

SETTING='conversation:preferences'
ACTIONS={'desk_start','desk_models','desk_load','desk_open','desk_rename','desk_delete','desk_theme','desk_stop','desk_stream'}
def maybe(path):
    try:
        v=c.read(path)
        return v if isinstance(v,dict) else {}
    except (OSError,ValueError):return {}

def sources():
    native=runner.fg4_native.MODEL_DIR
    idx=maybe(native/'index.json')
    items=idx.get('models')
    for row in items if isinstance(items,list) else []:
        if not isinstance(row,dict):continue
        pin=row.get('sha256')
        filename=row.get('filename')
        if not isinstance(pin,str) or not isinstance(filename,str) or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,150}\.reggie',filename):continue
        key='fg4-'+pin[:24]
        yield key,native/filename,pin,key==idx.get('preferred')
    if not (c.DATA/'starter.json').is_file():
        for kind in ('parent_v3','parent_v2'):
            row=c.ASSETS['models'][kind]
            yield 'parent',c.DATA/'parents/original.reggie',row['sha256'],False
            yield 'parent',Path(os.getenv('FOUNDRY_PARENT',row['path'])),row['sha256'],False
    old=c.ASSETS['models'].get('previous_v2')
    if old:yield 'previous',Path(old['path']),old['sha256'],False
    imports=maybe(c.DATA/'registry.json').get('imports',{})
    if isinstance(imports,dict):
        for key,row in sorted(imports.items()):
            if isinstance(row,dict) and re.fullmatch(r'import-[a-f0-9]{16}',key):
                yield key,c.DATA/'models'/(key+'.reggie'),row.get('sha256'),False
    for info in sorted(c.RUNS.glob('*/export.json')):
        row=maybe(info)
        if row.get('verified') is True:
            yield info.parent.name,info.parent/'candidate.reggie',row.get('sha256'),False
    for info in sorted((c.DATA/'chat-models').glob('local-*.json')):
        row=maybe(info)
        if row.get('kind') in ('FG3','FG4'):
            yield info.stem,info.with_suffix('.reggie'),row.get('sha256'),False

@lru_cache(maxsize=128)
def validate(path,pin,stamp):
    # A full content check once per file identity/change. On selection the mapped bytes are checked again.
    r=reggie.open_model(path)
    h=r.metadata
    kind=h.get('model')
    if kind=='FG4':
        runner.fg4_native.validate(r,False)
        context=1024
    else:
        check(kind=='FG3' and r.tokenizer==c.read(c.VOCAB),'Unsupported language model')
        cfg=reggie.contract(h)
        reggie.check_fg3(cfg,r.index)
        context=cfg['context']
        check(16<=context<=8192,'Unsupported context')
    check(hashlib.sha256(r._map).hexdigest()==pin,'Model file changed')
    profile=runner.fg4_native.identify(h) if kind=='FG4' else None
    family_name=profile.name if profile and profile.key!='fg4' else None
    return kind,h.get('step'),context,h.get('precision') or r.index['wte.weight']['codec'],family_name

def catalog():
    found={};digests=set();names=set()
    for key,path,pin,preferred in sources():
        if key in found or not re.fullmatch('[a-zA-Z0-9_-]{1,80}',key):continue
        if not isinstance(pin,str) or not re.fullmatch('[a-f0-9]{64}',pin) or pin in digests:continue
        try:
            if not path.is_file() or path.resolve().parent!=path.parent.resolve():continue
            st=path.stat()
            if not 0<st.st_size<=2400*1024**2:continue
            kind,step,context,precision,family_name=validate(path,pin,(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
        except (OSError,ValueError,TypeError,KeyError,RuntimeError,OverflowError,IndexError,UnicodeError,AttributeError):
            continue
        if key.startswith('fg4-') and kind!='FG4':continue
        if key in ('parent','previous') and kind!='FG3':continue
        label=family_name or {'parent':'FG3.2 · 6,182','previous':'FG3.2 · 6,000'}.get(key)
        if not label:
            label=kind+' · '+(format(step,',') if type(step)==int else pin[:8])
        if label in names:label+=' · '+pin[:8]
        names.add(label);digests.add(pin)
        found[key]=dict(id=key,name=label,kind=kind,path=path,pin=pin,preferred=preferred,context=context,
                        precision=precision,bytes=st.st_size)
    return found

def choice(a):
    key=a.get('model')
    item=catalog().get(key) if isinstance(key,str) else None
    check(item is not None and item['pin']==a.get('digest'),'That model is unavailable or changed. Refresh the list and try again.')
    return item

def settings(**changes):
    with c.db() as db:
        if changes:db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT val FROM settings WHERE name=?',(SETTING,)).fetchone()
        saved=json.loads(row[0]) if row else {}
        if changes:
            saved.update(changes)
            db.execute('INSERT OR REPLACE INTO settings(name,val) VALUES (?,?)',(SETTING,json.dumps(saved)))
        return saved

def selected_key(found):
    prefs=settings()
    value=prefs.get('model')
    if prefs.get('digest'):
        for k,m in found.items():
            if m['pin']==prefs['digest']:return k
    elif value in found:return value
    return next((m['id'] for m in found.values() if m['preferred']),next(iter(found),None))

def load_choice(item,remember):
    loaded=runner.ENGINE.prime(item['id'],item['path'],item['pin'])
    check(loaded['id']==item['id'] and loaded['sha256']==item['pin'],'The selected model changed. Refresh the list.')
    if remember:settings(model=item['id'],digest=item['pin'])
    return dict(model=loaded['id'],digest=loaded['sha256'])

def manage(a):
    """Studio endpoint. The chat token has no access to file import or management."""
    op=a['op'];message=None
    if op=='library_add':
        before=catalog()
        entry=runner.register(a.get('path'),language_only=True,existing={m['pin']:k for k,m in before.items()})
        current=catalog()
        match=next((v for v in current.values() if v['pin']==entry['sha256']),None)
        check(match is not None,'The imported file could not be verified for Chat.')
        duplicate=any(x['pin']==entry['sha256'] for x in before.values())
        message=match['name']+(' is already in the list.' if duplicate else ' is available in Chat.')
    elif op=='library_default':
        item=choice(a)
        load_choice(item,True)
        message='New Chat windows will open with '+item['name']+'.'
    else:check(op=='library_languages','Unknown model action')
    found=catalog()
    models=[]
    for m in found.values():
        key=m['id']
        origin='Local import' if key.startswith(('local-','import-')) else 'FG4 export' if key.startswith('fg4-') else 'Recovered' if key in ('parent','previous') else 'Project export'
        models.append(dict(id=key,name=m['name'],kind=m['kind'],precision=m['precision'],bytes=m['bytes'],
                           digest=m['pin'],context=m['context'],file=m['path'].name,source=origin))
    return dict(models=models,selected=selected_key(found),message=message)

def compatible(items):
    return bool(items) and all(not m.get('notes') and (m['role']=='user' or
        (m['role']=='assistant' and m.get('meta',{}).get('surface')!='lab' and m.get('meta',{}).get('kind') in ('FG3','FG4'))) for m in items)

def history():
    with c.db() as db:
        rows=db.execute('SELECT id,name,model,changed,version,items FROM conversations ORDER BY changed DESC')
        return [dict(id=i,title=t,model=m,changed=a,version=v) for i,t,m,a,v,raw in rows if compatible(json.loads(raw))]

def opened(key):
    thread=chats.read(key)
    check(compatible(thread['items']),'Choose a conversation in this window.')
    return thread

def present(thread):
    # Keep internal diagnostics in the database. Only text and conversational state go to the page.
    items=[]
    for source in thread['items']:
        meta=source.get('meta',{})
        items.append(dict(role=source['role'],content=source['content'],model=meta.get('model'),
                          stopped=meta.get('stop')=='cancelled',omitted=meta.get('dropped_messages',0)))
    # The file identity follows the latest reply, even when its catalog name changes.
    last=next((x.get('meta',{}) for x in reversed(thread['items']) if x['role']=='assistant'),{})
    return dict(thread,items=items,digest=last.get('sha256'))

def action(a):
    chats.init()
    op=a['op']
    if op in ('desk_start','desk_models'):
        found=catalog()
        data=dict(models=[dict(id=k,name=m['name'],digest=m['pin']) for k,m in found.items()],
                  model=selected_key(found))
        if op=='desk_start':data.update(light=bool(settings().get('light')),chats=history())
        return data
    if op=='desk_load':
        m=choice(a)
        return load_choice(m,a.get('remember') is True)
    if op=='desk_theme':
        check(type(a.get('light'))==bool,'Invalid theme')
        settings(light=a['light'])
        return True
    if op=='desk_stop':
        with chats.guard:
            stop=chats.requests.get('desk:'+str(a.get('id')))
            if stop:stop.set()
        return bool(stop)
    if op in ('desk_open','desk_rename','desk_delete'):
        t=opened(a['id'])
        if op=='desk_open':return present(t)
        check(t['version']==a.get('version'),'Chat changed in another window. Reopen it first.')
        if op=='desk_delete':
            return chats.remove(t['id'],t['version'],a.get('confirm'))
        title=a.get('title','').strip()
        check(0<len(title)<=100,'Use a title between 1 and 100 characters.')
        return present(chats.store(dict(t,title=title)))
    raise ValueError('Unknown conversation action')

def reply_only(source,stop):
    """Stop at the next generated speaker boundary, even when it spans byte tokens."""
    marks=('\nUser:','\nReggie:','\nSystem:','\nAssistant:')
    pending='';ended=False
    for ev in source:
        if 'done' in ev:
            if pending and not ended:yield dict(delta=pending)
            if ended:ev['done']['stop']='turn'
            yield ev
            break
        pending+=ev['delta']
        index=min((pending.find(m) for m in marks if m in pending),default=-1)
        if index>=0:
            if pending[:index]:yield dict(delta=pending[:index])
            pending='';ended=True;stop.set()
            continue
        hold=max((k for k in range(1,min(11,len(pending))+1) if any(m.startswith(pending[-k:]) for m in marks)),default=0)
        output,pending=pending[:len(pending)-hold],pending[len(pending)-hold:]
        if output and not ended:yield dict(delta=output)

def events(a):
    chats.init()
    check(set(a)<={'op','id','version','model','digest','question','branch','request'},'Send a text message only.')
    key=a.get('request')
    check(isinstance(key,str) and re.fullmatch('[a-zA-Z0-9-]{12,65}',key),'Invalid message ID')
    rid='desk:'+key
    stop=threading.Event()
    with chats.guard:
        check(rid not in chats.requests,'That message is already being sent.')
        chats.requests[rid]=stop
    try:
        m=choice(a)
        question=a.get('question','').strip()
        check(question and len(question)<=16000,'Send a shorter message.')
        if a.get('id'):
            t=opened(a['id'])
            check(t['version']==a.get('version'),'This chat changed in another window. Reopen it to continue.')
        else:t=dict(id=c.uuid.uuid4().hex,title=' '.join(question.split())[:70],version=0,items=[])
        if 'branch' in a:
            j=a['branch']
            check(type(j)==int and 0<=j<len(t['items']) and j%2==0,'Choose a message to edit.')
            t=dict(id=c.uuid.uuid4().hex,title=('Copy of '+t['title'])[:100],version=0,items=t['items'][:j])
        t['model']=m['id']
        t['items'].append(dict(role='user',content=question))
        messages=chats.msgs(t)
        # Keep the full thread on disk. Fit the most recent complete turns on this model.
        initial=len(messages)
        messages=messages[-99:]
        while len(messages)>1 and sum(len(v['content']) for v in messages)>64000:messages=messages[2:]
        size=len(c.TOK.encode('User: '+question+'\nReggie:',True,False))
        limit=min(192,m['context']-size)
        check(limit>=1,'This message is too long for the selected model. Try sending a shorter part.')
        config=dict(messages=messages,model=m['id'],device='cpu',temperature=0,max_tokens=limit)
        source=runner.ENGINE.stream(config,stop,file=m['path'],pin=m['pin'])
        chunks=[];result=None
        try:
            for ev in reply_only(source,stop):
                if 'delta' in ev:
                    chunks.append(ev['delta']);yield ev
                else:result=ev['done']
        finally:source.close()
        check(result is not None,'The reply was interrupted. Try again.')
        text=''.join(chunks).strip()
        if not text and result['stop']=='cancelled':
            yield dict(cancelled=True);return
        check(text,'The model returned an empty answer. Try rephrasing your message.')
        result['surface']='conversation'
        result['dropped_messages']=result.get('dropped_messages',0)+initial-len(messages)
        t['items'].append(dict(role='assistant',content=text,meta=result))
        yield dict(thread=present(chats.store(t)))
    finally:
        with chats.guard:chats.requests.pop(rid,None)
