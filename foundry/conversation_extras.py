"""Chat-only history search and explicit sampled retries. Preserve first-answer decoding."""
import json,re,secrets,threading,uuid
import conversation as chat
import chat_service as chats
import core as c
from core import check

def search(a):
    check(set(a)=={'op','query'} and isinstance(a.get('query'),str),'Search using plain text.')
    text=a['query'].strip()
    check(0<len(text)<=160,'Use up to 160 search characters.')
    pattern=re.compile(re.escape(text),re.IGNORECASE)
    result=[]
    chats.init()
    with c.db() as db:
        rows=db.execute('SELECT id,name,items FROM conversations ORDER BY changed DESC')
        for key,title,raw in rows:
            items=json.loads(raw)
            if not chat.compatible(items):continue
            # Most titles repeat the first question. Prefer a jump to the latest matching turn.
            for i in range(len(items)-1,-1,-1):
                content=items[i]['content']
                match=pattern.search(content)
                if not match:continue
                left=max(0,match.start()-32)
                right=min(len(content),match.end()+60)
                snippet=('…' if left else '')+content[left:right].replace('\n',' ')+('…' if right<len(content) else '')
                result.append(dict(id=key,index=i,snippet=snippet))
                break
            else:
                if pattern.search(title):result.append(dict(id=key))
    return result

def retry(a):
    chats.init()
    check(set(a)=={'op','request','model','digest','id','version','branch'},'Choose an existing answer to retry.')
    key=a['request']
    check(isinstance(key,str) and re.fullmatch('[a-zA-Z0-9-]{12,65}',key),'Invalid request ID')
    model=chat.choice(a)
    original=chat.opened(a['id'])
    check(type(a['version']) is int and original['version']==a['version'],'This chat changed. Reopen it first.')
    j=a['branch']
    items=original['items']
    check(type(j) is int and 0<=j<len(items)-1 and j%2==0 and items[j]['role']=='user'
          and items[j+1]['role']=='assistant','Select a completed answer.')
    question=items[j]['content']
    size=len(c.TOK.encode('User: '+question+'\nReggie:',True,False))
    limit=min(192,model['context']-size)
    check(limit>=1,'This message is too long for the selected model.')
    messages=chats.msgs(dict(items=items[:j+1]))[-99:]
    while len(messages)>1 and sum(len(v['content']) for v in messages)>64000:messages=messages[2:]
    seed=secrets.randbelow(2147483648)
    cfg=dict(messages=messages,model=model['id'],device='cpu',temperature=.65,top_k=12,seed=seed,max_tokens=limit)
    rid='desk:'+key
    stop=threading.Event()
    with chats.guard:
        check(rid not in chats.requests,'This reply is already in progress.')
        chats.requests[rid]=stop
    try:
        stream=chat.runner.ENGINE.stream(cfg,stop,file=model['path'],pin=model['pin'])
        chunks=[];result=None
        try:
            for event in chat.reply_only(stream,stop):
                if 'delta' in event:
                    chunks.append(event['delta'])
                    yield event
                else:result=event['done']
        finally:stream.close()
        check(result is not None,'Reply interrupted. The original chat is unchanged.')
        answer=''.join(chunks).strip()
        if result['stop']=='cancelled':
            yield dict(cancelled=True)
            return
        check(answer,'This attempt returned no text. The original chat is unchanged.')
        if answer==items[j+1]['content'] and items[j+1].get('meta',{}).get('sha256')==model['pin']:
            yield dict(unchanged=True)
            return
        check(chat.opened(a['id'])['version']==a['version'],'This chat changed. Reopen it first.')
        result.update(surface='conversation',retry=True,seed=seed,temperature=cfg['temperature'],top_k=cfg['top_k'],
                      dropped_messages=result.get('dropped_messages',0)+j+1-len(messages))
        thread=dict(id=uuid.uuid4().hex,title=('Alternative · '+original['title'])[:100],
                    model=model['id'],version=0,items=items[:j+1])
        thread['items'].append(dict(role='assistant',content=answer,meta=result))
        yield dict(thread=chat.present(chats.store(thread)))
    finally:
        with chats.guard:chats.requests.pop(rid,None)
