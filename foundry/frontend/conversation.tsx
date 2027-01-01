import React,{useEffect,useLayoutEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowDown,ArrowUp,Check,ChevronDown,Copy,LoaderCircle,MessageSquare,Moon,PanelLeft,Pencil,Plus,RefreshCw,RotateCcw,Search,Square,Sun,Trash2,X} from 'lucide-react'

type Model={id:string,name:string,digest:string}
type Message={role:'user'|'assistant',content:string,model?:string,stopped?:boolean,omitted?:number}
type Match={id:string,index?:number,snippet?:string}
type Summary={id:string,title:string,model:string,version:number,changed:number}
type Thread=Summary&{items:Message[],digest?:string|null}
type Session={models:Model[],chats:Summary[],model:string|null,light:boolean}
type Catalog=Pick<Session,'models'|'model'>
function forThread(models:Model[],thread:Thread){
  return models.find(m=>thread.digest?m.digest===thread.digest:m.id===thread.model)
}
const token=document.querySelector<HTMLMetaElement>('meta[name=token]')!.content
async function post(op:string,data:object={}){
  const r=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Foundry':token},body:JSON.stringify({op,...data})})
  if(!r.ok)throw Error((await r.json().catch(()=>null))?.error||'The local chat is unavailable. Please reopen Reggie Chat.')
  return r
}
async function api(op:string,data:object={}){return (await post(op,data)).json()}
async function reply(data:object,show:(s:string)=>void,retry=false):Promise<Thread|null|'same'>{
  const response=await post(retry?'desk_retry':'desk_stream',data)
  if(!response.body)throw Error('No reply received. Try again.')
  const reader=response.body.getReader(),decoder=new TextDecoder()
  let buffer='',answer='',saved:Thread|null=null,cancelled=false
  try{
    while(true){
      const {value,done}=await reader.read()
      buffer+=decoder.decode(value,{stream:!done})
      const lines=buffer.split('\n')
      buffer=lines.pop()||''
      for(const line of lines){
        if(!line.trim())continue
        const ev=JSON.parse(line)
        if(ev.error)throw Error(ev.error)
        if(ev.delta){answer+=ev.delta;show(answer)}
        if(ev.thread)saved=ev.thread
        if(ev.cancelled)cancelled=true
        if(ev.unchanged)return 'same'
      }
      if(done)break
    }
  }finally{reader.releaseLock()}
  if(!saved&&!cancelled)throw Error('The reply was interrupted. Reopen this chat to see the last saved message.')
  return saved
}

function Icon({name,run,children,disabled=false}:{name:string,run:()=>void,children:React.ReactNode,disabled?:boolean}){
  return <button type="button" title={name} aria-label={name} className="icon" onClick={run} disabled={disabled}>{children}</button>
}
function Face(){return <img className="face" src="/face.svg" alt="" draggable={false}/>}
function day(seconds:number){
  const t=new Date(seconds*1000),d=new Date()
  const diff=Math.round((d.setHours(0,0,0,0)-t.setHours(0,0,0,0))/86400000)
  return diff<1?'Today':diff===1?'Yesterday':diff<7?'This week':'Earlier'
}

function Chat(){
  const [light,theme]=useState(false),[side,sidebar]=useState(window.innerWidth>730)
  const [models,setModels]=useState<Model[]>([]),[selected,select]=useState<Model|null>(null)
  const [loading,load]=useState(''),[discovering,scan]=useState(true),[waiting,wait]=useState(false)
  const [history,setHistory]=useState<Summary[]>([]),[thread,open]=useState<Thread|null>(null)
  const [filter,search]=useState(''),[draft,write]=useState(''),[branch,edit]=useState<number>()
  const [matches,match]=useState<Match[]|null>(null)
  const [notice,notify]=useState(''),[target,highlight]=useState<number>()
  const drafts=useRef(new Map<string,{text:string,branch?:number,original?:string}>())
  const original=useRef<string>('')
  const [request,start]=useState(''),[sending,sendText]=useState(''),[response,answer]=useState('')
  const [error,fail]=useState(''),[copied,mark]=useState(-1),[scrolled,scrollUp]=useState(false)
  const [prompt,confirm]=useState<'rename'|'delete'|null>(null),[title,rename]=useState('')
  const input=useRef<HTMLTextAreaElement>(null),scroll=useRef<HTMLDivElement>(null),dialog=useRef<HTMLDialogElement>(null)
  const picker=useRef<HTMLSelectElement>(null)
  const follow=useRef(true),sendingNow=useRef(false),stopWanted=useRef(false)
  const busy=!!request||!!loading||discovering||waiting
  const items=thread?.items||[],visible=items.slice(0,branch)
  const fresh=!visible.length&&!request&&branch===undefined
  const hits=new Map(matches?.map(m=>[m.id,m]))
  const query=filter.trim()
  const matched=history.filter(h=>!query||hits.has(h.id))
  useEffect(()=>{
    let active=true
    if(!query){match(null);return}
    const timer=setTimeout(()=>api('desk_search',{query}).then(rows=>{if(active)match(rows)})
      .catch(e=>{if(active){match([]);report(e)}}),180)
    return()=>{active=false;clearTimeout(timer)}
  },[query,history])
  useEffect(()=>{
    if(!notice)return
    const timer=setTimeout(()=>notify(''),5500)
    return()=>clearTimeout(timer)
  },[notice])
  const model=loading||selected?.id||''
  function report(e:unknown){fail(e instanceof Error?e.message:'Please try again.')}
  function focus(){requestAnimationFrame(()=>input.current?.focus())}
  function bottom(){follow.current=true;scrollUp(false);if(scroll.current)scroll.current.scrollTop=scroll.current.scrollHeight}
  function narrow(){if(window.innerWidth<=730)sidebar(false)}
  async function loadModel(item:Model,remember:boolean){
    load(item.id);fail('')
    try{
      const ready=await api('desk_load',{model:item.id,digest:item.digest,remember})
      if(ready.model!==item.id||ready.digest!==item.digest)throw Error('Model changed. Please refresh the list.')
      select(item);focus()
    }catch(e){report(e)}
    finally{load('')}
  }
  async function refresh(first=false,fromDefault=false){
    scan(true);fail('')
    try{
      const session:Session=await api('desk_start')
      setHistory(session.chats);setModels(session.models)
      if(first)theme(session.light)
      const current=session.models.find(m=>m.id===selected?.id&&m.digest===selected?.digest)
      if(!current)select(null)
      const reopening=thread&&!fromDefault
      const next=(!fromDefault&&current)||(reopening?forThread(session.models,thread):session.models.find(m=>m.id===session.model)||session.models[0])
      if(fromDefault&&next?.id!==selected?.id)select(null)
      if(next)await loadModel(next,false)
      else fail(session.models.length?'The model for this chat is unavailable. Choose a model to continue.':'Import an FG3 or FG4 .reggie file in Foundry’s Model library, then return to Chat.')
      if(first)await api('ready')
    }catch(e){report(e)}
    finally{scan(false)}
  }
  function newChat(){
    if(thread)remember()
    else drafts.current.delete('')
    enter(null);search('');match(null)
    refresh(false,true)
  }
  useEffect(()=>{refresh(true)},[])
  // Keep each open conversation on its chosen model. Discover imports made in a separate
  // Foundry window without changing the draft, reloading weights or moving keyboard focus.
  useEffect(()=>{
    if(busy)return
    let active=true,scanning=false
    async function checkModels(){
      if(scanning||!active)return
      scanning=true
      try{
        const next:Catalog=await api('desk_models')
        if(!active)return
        setModels(next.models)
        if(selected&&!next.models.some(m=>m.id===selected.id&&m.digest===selected.digest)){
          select(null)
          fail(next.models.length?'Your model is unavailable. Select another model.':'Import an FG3 or FG4 .reggie file in Foundry’s Model library, then return to Chat.')
        }
      }catch(e){if(active)report(e)}
      finally{scanning=false}
    }
    window.addEventListener('focus',checkModels)
    return()=>{active=false;window.removeEventListener('focus',checkModels)}
  },[busy,selected])
  useLayoutEffect(()=>{
    // An unselected native picker otherwise shows the first model, even if loading failed.
    if(!model&&picker.current)picker.current.selectedIndex=-1
  })
  useLayoutEffect(()=>{if(input.current){const box=input.current;box.style.height='auto';box.style.height=Math.min(190,box.scrollHeight)+'px'}},[draft,fresh,request])
  useLayoutEffect(()=>{if(follow.current)bottom()},[response,thread,request,branch])
  useEffect(()=>{if(!prompt)return;const box=dialog.current;box?.showModal();return()=>box?.close()},[prompt])
  useEffect(()=>{if(copied<0)return;const timer=setTimeout(()=>mark(-1),1600);return()=>clearTimeout(timer)},[copied])
  function receive(t:Thread){
    open(t);setHistory(prev=>[t,...prev.filter(x=>x.id!==t.id)])
  }
  function remember(){
    const key=thread?.id||''
    if(draft||branch!==undefined)drafts.current.set(key,{text:draft,branch,original:original.current})
    else drafts.current.delete(key)
  }
  function enter(t:Thread|null,index?:number){
    const saved=drafts.current.get(t?.id||'')
    original.current=saved?.original||''
    open(t);write(saved?.text||'');edit(saved?.branch);mark(-1);fail('');notify('');narrow();follow.current=index===undefined;scrollUp(false);focus()
    highlight(index)
    if(index!==undefined)requestAnimationFrame(()=>{
      const row=scroll.current?.querySelector('[data-message="'+index+'"]')
      if(row)row.scrollIntoView({block:'center'})
      else bottom()
    })
  }
  async function go(id:string){
    wait(true);fail('')
    try{
      const t:Thread=await api('desk_open',{id})
      remember();enter(t,query?hits.get(t.id)?.index:undefined)
      const old=forThread(models,t)
      if(!old){
        select(null)
        fail('The model for this chat is unavailable. Choose a model to continue.')
      }else if(old.id!==selected?.id||old.digest!==selected?.digest){
        select(null)
        await loadModel(old,false)
      }
    }catch(e){report(e)}
    finally{wait(false)}
  }
  async function send(question=draft,index=branch,retry=false){
    const q=question.trim()
    if(busy||!q||!selected||sendingNow.current)return
    const id=crypto.randomUUID()
    const previous={text:draft,index:branch}
    if(retry)remember()
    notify('');highlight(undefined)
    sendingNow.current=true;stopWanted.current=false;start(id);fail('');sendText(q);edit(index);write('');answer('');follow.current=true
    try{
      const input={request:id,model:selected.id,digest:selected.digest,id:thread?.id,version:thread?.version,branch:index}
      const t=await reply(retry?input:{...input,question:q},answer,retry)
      if(t==='same'){
        edit(previous.index);write(previous.text)
        notify('Reggie gave the same answer. Your original chat is unchanged.')
      }else if(t){
        if(!retry){
          const key=thread?.id||''
          if(index!==undefined&&original.current)drafts.current.set(key,{text:original.current})
          else drafts.current.delete(key)
        }
        original.current='';receive(t);edit(undefined);mark(-1);search('');match(null)
        if(retry)notify('Alternative saved in a new chat. Your original is still in history.')
      }else{edit(previous.index);write(previous.text)}
    }catch(e){edit(previous.index);write(previous.text);report(e)}
    finally{sendingNow.current=false;start('');sendText('');answer('');focus()}
  }
  async function stop(){
    if(!request||stopWanted.current)return
    stopWanted.current=true
    try{
      // The first click can precede the POST reaching the local server.
      for(let i=0;i<4&&sendingNow.current;i++){
        if(await api('desk_stop',{id:request}))break
        await new Promise(resolve=>setTimeout(resolve,90))
      }
    }catch(e){report(e)}
    finally{stopWanted.current=false}
  }
  async function manage(){
    if(!thread||!prompt)return
    const current={id:thread.id,version:thread.version}
    wait(true);fail('')
    try{
      if(prompt==='rename')receive(await api('desk_rename',{...current,title}))
      else{
        await api('desk_delete',{...current,confirm:true})
        drafts.current.delete(thread.id)
        setHistory(h=>h.filter(x=>x.id!==thread.id));enter(null)
      }
      confirm(null)
    }catch(e){report(e);confirm(null)}
    finally{wait(false)}
  }
  async function copy(m:Message,i:number){
    try{await navigator.clipboard.writeText(m.content);mark(i)}
    catch{fail('Select the message text and press Ctrl+C to copy it.')}
  }
  function turn(m:Message,i:number,pending=false){
    const self=m.role==='user'
    return <article key={i} data-message={i} className={(self?'user':'assistant')+(i===target?' match':'')} aria-label={self?'You':'Reggie'}>
      {!self&&<Face/>}
      <div className="turn">
        {pending&&!m.content?<div role="status" aria-label="Reggie is replying" className="typing"><i/><i/><i/></div>:<div className="text" dir="auto">{m.content}</div>}
        {!pending&&<div className="actions">
          <Icon name={copied===i?'Copied':'Copy message'} run={()=>copy(m,i)}>{copied===i?<Check/>:<Copy/>}</Icon>
          {self?<Icon name="Edit message" disabled={busy} run={()=>{if(branch===undefined)original.current=draft;edit(i);write(m.content);fail('');highlight(undefined);focus();bottom()}}><Pencil/></Icon>:
            <Icon name="Try again" disabled={busy||!selected} run={()=>send(items[i-1].content,i-1,true)}><RotateCcw/></Icon>}
          {m.stopped&&<small>Stopped</small>}
          {!!m.omitted&&<small>Earlier messages didn’t fit in this reply.</small>}
        </div>}
      </div>
    </article>
  }
  return <div className={'chat'+(light?' light':'')+(side?' expanded':'')}>
    {side&&<>
      <button type="button" className="shade" aria-label="Close history" onClick={()=>sidebar(false)}/>
      <aside>
        <div className="brand"><Face/><strong>Reggie</strong><Icon name="Hide sidebar" run={()=>sidebar(false)}><PanelLeft/></Icon></div>
        <button type="button" className="new" disabled={busy} onClick={newChat}><Plus/>New chat</button>
        <label className="search"><Search/><input type="search" maxLength={160} aria-label="Search chats" placeholder="Chats and messages" title="Search chats and messages" value={filter} onChange={e=>{match(null);search(e.target.value)}}/></label>
        <nav aria-label="Conversations">
          {!matched.length&&<><h2>Recent</h2><p>{query?matches===null?'Searching…':'No chats found.':'Your chats will appear here.'}</p></>}
          {matched.map((h,i)=><React.Fragment key={h.id}>
            {(i===0||day(h.changed)!==day(matched[i-1].changed))&&<h2>{day(h.changed)}</h2>}
            <button type="button" className={thread?.id===h.id?'current':''} disabled={busy} onClick={()=>go(h.id)} title={h.title}><MessageSquare/><span>{h.title}{query&&hits.get(h.id)?.snippet&&<small>{hits.get(h.id)?.snippet}</small>}</span></button>
          </React.Fragment>)}
        </nav>
        <button type="button" className="mode" onClick={async()=>{try{await api('desk_theme',{light:!light});theme(!light)}catch(e){report(e)}}}>
          {light?<Moon/>:<Sun/>}{light?'Dark mode':'Light mode'}
        </button>
      </aside>
    </>}
    <main>
      <header>
        {!side&&<Icon name="Show sidebar" run={()=>sidebar(true)}><PanelLeft/></Icon>}
        {models.length>0&&<div className="picker">
          <select ref={picker} aria-label="Chat model" disabled={busy} value={model} onChange={e=>loadModel(models.find(m=>m.id===e.target.value)!,true)}>
            {models.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}
          </select><ChevronDown/>
        </div>}
        <div className="state" role="status" aria-live="polite">{loading||discovering?<><LoaderCircle className="spin"/>{loading?'Loading…':'Finding models…'}</>:selected?<><i/><span>Ready</span></>:null}</div>
        <div className="tools">
          {thread&&<>
            <Icon name="Rename chat" disabled={busy} run={()=>{rename(thread.title);confirm('rename')}}><Pencil/></Icon>
            <Icon name="Delete chat" disabled={busy} run={()=>confirm('delete')}><Trash2/></Icon>
          </>}
          {!side&&<Icon name="New chat" disabled={busy} run={newChat}><Plus/></Icon>}
        </div>
      </header>
      <section className={fresh?'start':'ongoing'}>
        {fresh?<div className="hello"><Face/><h1>How can I help?</h1></div>:
          <div className="scroll" ref={scroll} onScroll={e=>{const s=e.currentTarget;follow.current=s.scrollHeight-s.scrollTop-s.clientHeight<75;scrollUp(!follow.current)}}>
            <div className="conversation" role="log" aria-label="Messages">
              {visible.map((m,i)=>turn(m,i))}
              {request&&<>{turn({role:'user',content:sending},visible.length,true)}{turn({role:'assistant',content:response},visible.length+1,true)}</>}
            </div>
          </div>}
        <div className="compose">
          {scrolled&&!fresh&&<button type="button" className="latest" aria-label="Latest message" onClick={bottom}><ArrowDown/></button>}
          {notice&&!error&&<div className="notice" role="status">{notice}</div>}
          {error&&<div role="alert" className="warning"><span>{error}</span><Icon name="Refresh models" run={()=>refresh()} disabled={busy}><RefreshCw/></Icon>{selected&&<Icon name="Dismiss" run={()=>fail('')}><X/></Icon>}</div>}
          {branch!==undefined&&!request&&<div className="editing">Sending will start a new chat from here.<Icon name="Cancel edit" run={()=>{edit(undefined);write(original.current);original.current='';focus()}}><X/></Icon></div>}
          <form onSubmit={e=>{e.preventDefault();send()}}>
            <textarea aria-label="Message Reggie" ref={input} rows={1} dir="auto" maxLength={16000} placeholder="Message Reggie" value={draft}
              disabled={!!request} onChange={e=>write(e.target.value)}
              onKeyDown={e=>{if(e.key==='Escape'&&branch!==undefined){edit(undefined);write(original.current);original.current='';return}if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();send()}}}/>
            {request?<button key="stop" type="button" className="send" aria-label="Stop reply" onClick={stop}><Square size={15} fill="currentColor"/></button>:
              <button key="send" type="submit" className="send" aria-label="Send message" disabled={!draft.trim()||!selected||busy}><ArrowUp/></button>}
          </form>
          <div className="hint">Enter to send <span>·</span> Shift + Enter for a new line</div>
        </div>
      </section>
    </main>
    {prompt&&<dialog ref={dialog} aria-labelledby="heading" onCancel={()=>confirm(null)}>
      <form onSubmit={e=>{e.preventDefault();manage()}}>
        <h2 id="heading">{prompt==='delete'?'Delete this chat?':'Rename chat'}</h2>
        {prompt==='delete'?<p>“{thread?.title}” will be removed from this device. This can’t be undone.</p>:
        <input autoFocus aria-label="Chat title" value={title} maxLength={100} onChange={e=>rename(e.target.value)}/>}
        <div><button type="button" onClick={()=>confirm(null)}>Cancel</button><button disabled={waiting||(prompt==='rename'&&!title.trim())} type="submit">{prompt==='delete'?'Delete':'Save'}</button></div>
      </form>
    </dialog>}
  </div>
}
createRoot(document.getElementById('root')!).render(<Chat/>)
