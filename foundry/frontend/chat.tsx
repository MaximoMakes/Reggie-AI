import React,{useState as state,useEffect as effect,useRef as ref} from 'react'
import {Compare,Health,ReaderReport,place,glossary,Copied,sourceOf} from './reader'
import {Storage,ReleaseResults,twoFacts} from './release'
import {Activity,GitCompareArrows,HardDrive} from 'lucide-react'
import {api} from './ui'
import {Plus,ArrowUp,ArrowUpRight,PanelLeft,Search,Sun,Moon,ClipboardCheck,Copy,Paperclip,Pencil,GitBranch,RotateCcw,Settings2,ChevronDown,Trash2,FileDown,Cpu,FlaskConical,SlidersHorizontal,X,Layers3,Square,Check,MessageSquare,Box,Ellipsis,Upload} from 'lucide-react'

const fg4Prompts=[
 ['Check a reading','Two people, different units','Ben measured +84.02 kg.\nLin measured -2.017 mV.','What did Lin measure?'],
 ['Find what changed','Read a short handover','Kara brought the lantern to the hall. She handed the lantern to Joel.','Who has the lantern now?'],
 ['Ask for missing information','See whether Reggie abstains','Belen has a lime ticket. Karim has an orange ticket.',"What colour is Ivy’s ticket?"],
 ['Start a conversation','Try an open response','','I have half an hour to spend outdoors. What could I do?']
]
const measurements=[
 ['Read a measurement','Keep the sign and precision','Inez recorded +41.700 mV.\nTariq recorded -28.40 mV.','What did Inez record?'],
 ['Check a correction','An approved change','Ara recorded 21.50 kPa.\nFor Ara, the change to 42.00 kPa was approved.','What is the current value for Ara?'],
 ['Spot a missing value','Ask about a different person','Sam recorded 6.75 kg.\nJan recorded 9.50 kg.','What did Noor record?'],
 ['Test a negation','One word changes the answer','Ara recorded 21.50 kPa.\nFor Ara, the change to 42.00 kPa was not approved.','What is the current value for Ara?']
]
const readerPrompts=[place,measurements[1],glossary,measurements[3]],latest=[twoFacts,place,measurements[1],glossary]
const prose=[
 ['Start a story','A morning in the mountains','','At sunrise, the last chairlift on the mountain started moving on its own.'],
 ['Compare two readings','Try a short factual prompt',measurements[0][2],measurements[0][3]],
 ['Finish a thought','An experiment in prose','','The first thing I noticed when I opened the door was'],
 ['Try a correction','Use the latest approved value',measurements[1][2],measurements[1][3]]
]
function Face(){return <svg className="hex" viewBox="0 0 100 100" aria-hidden="true"><path d="M50 4 90 27V73L50 96 10 73V27Z"/><path className="f" d="M25 36h19v5H25zM56 36h19v5H56zM31 45h9v11h-9zM60 45h9v11h-9z"/><path className="m" d="M35 70q17 8 31-4"/></svg>}
function download(name:string,txt:string){
 const el=document.createElement('a'),url=URL.createObjectURL(new Blob([txt],{type:'application/octet-stream'}))
 el.href=url;el.download=name;el.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
}
function Research({choose,go}:any){
 const [report,set]=state<any>(),[err,error]=state('')
 effect(()=>{api('chat_research').then(set).catch(e=>error(e.message))},[])
 if(!report)return <p>{err||'Reading the experiment log…'}</p>
 const arms=report.arms
 return <><ReleaseResults choose={choose}/><ReaderReport choose={choose}/><div className="s-kicker">RTX 3080 / 9 RUNS</div>
 <h3>Does pairing changes help?</h3>
 <p>We changed one fact and required both answers to be right. Each method used 240 updates per seed. Columns show complete pairs across three runs of the same tests.</p>
 <table><thead><tr><th>Practice</th><th>New / 288</th><th>Reworded / 144</th></tr></thead>
 <tbody>{['Baseline','shuffle','paired','balanced'].map((arm,i)=><tr key={arm}><td>{['Parent','Shuffled','Paired','Balanced pairs'][i]}</td>
 {['new','transfer'].map(k=><td key={k}>{report.seeds.reduce((sum:number,s:number)=>sum+arms[(i?arm:'paired')+'-'+s].scores[k][i?'candidate':'parent'].pairs,0)}</td>)}</tr>)}</tbody></table>
 <p>The balanced schedule led on the new checks. Shuffling won on different wording. The writers still struggle with unfamiliar verbs. These are public development tests.</p>
 <h3>Try a paired writer</h3><p>Choose a seed for chat. This leaves your training parent unchanged.</p>
 {report.seeds.map((s:number)=>{const r=arms['paired-'+s].scores;return <button key={s} className="s-link" onClick={()=>choose('sequence-'+s)}>Sequence {s} <span>{r.new.candidate.pairs}/96 new · {r.transfer.candidate.pairs}/48 reworded</span><ArrowUpRight/></button>})}
 <button className="s-link" onClick={()=>go(7)}><FlaskConical/>Open Writer lab</button>
 <button className="s-link" onClick={()=>download('curriculum.json',JSON.stringify(report,null,2))}><FileDown/>Save experiment log</button></>
}
async function stream(args:any,change:(t:string)=>void){
 const res=await fetch('/api',{method:'POST',headers:{'X-Foundry':document.querySelector<HTMLMetaElement>('meta[name=token]')!.content,'Content-Type':'application/json'},body:JSON.stringify({op:'chat_stream',...args})})
 if(!res.ok||!res.body)throw Error('Cannot connect to the local runner. Reload Foundry.')
 const reader=res.body.getReader(),decode=new TextDecoder()
 let pending='',reply='',thread:any
 while(true){
  const {value,done}=await reader.read()
  pending+=decode.decode(value,{stream:!done})
  const parts=pending.split('\n');pending=parts.pop()!
  for(const line of parts){
   if(!line)continue
   const data=JSON.parse(line)
   if(data.error)throw Error(data.error)
   if(data.delta){reply+=data.delta;change(reply)}
   if(data.thread)thread=data.thread
  }
  if(done)break
 }
 if(!thread)throw Error('Incomplete stream. Reopen the conversation to check the last saved reply.')
 return thread
}
function Icon({label,children,click,disabled}:any){return <button type="button" title={label} aria-label={label} className="s-icon" onClick={click} disabled={disabled}>{children}</button>}
export function ModelLab({active,studio}:any){
 const [list,set]=state<any>({chats:[],models:[],counts:{}}),[model,select]=state('reader-7')
 const [thread,show]=state<any>(null),[panel,open]=state(''),[side,toggle]=state(window.innerWidth>760),[light,theme]=state(false)
 const [queue,setQueue]=state<any>({raw:'',result:null})
 const [filter,search]=state(''),[draft,text]=state(''),[notes,note]=state(''),[editNotes,edit]=state(false),[fork,branch]=state<number>(),[request,start]=state(''),[reply,answer]=state(''),[err,error]=state(''),[tip,say]=state(''),[waiting,wait]=state(false)
 const [cfg,config]=state({temperature:0,device:'auto',max_tokens:96,top_k:40,seed:631}),[path,file]=state(''),[title,name]=state(''),[at,index]=state(1),[fix,correct]=state(''),[checked,check]=state(false),[query,find]=state(''),[refs,results]=state<any[]>(null)
 const bottom=ref<HTMLDivElement>(),input=ref<HTMLTextAreaElement>(),upload=ref<HTMLInputElement>(),modal=ref<HTMLDialogElement>(),pin=ref(true),busy=!!request||waiting
 const current=list.models.find(m=>m.id===model),fg4=current?.kind==='FG4',writer=current?.kind==='writer',messages=thread?.items||[],rows=messages.slice(0,fork),fresh=!thread&&!request
 const inherited=writer&&rows.some(m=>m.role==='user'&&(m.notes||m.content.trim().includes('\n')))
 function fail(e:any){error(e?.message||String(e))}
 async function act(fn:()=>Promise<void>){if(waiting)return;error('');wait(true);try{await fn()}catch(e){fail(e)}finally{wait(false)}}
 const initial=ref(true)
 async function refresh(){
  const r=await api('chat_list')
  if(initial.current){
   initial.current=false
   const p=r.preferences||{}
   if(r.models.some(m=>m.id===p.model))select(p.model)
   else if(r.models.some(m=>m.preferred))select(r.models.find(m=>m.preferred).id)
   if(p.light)theme(true)
  }
  set(r);return r
 }
 const writing=ref(Promise.resolve())
 function persist(model:string,light:boolean){
  writing.current=writing.current.then(async()=>{await api('chat_prefs',{settings:{model,light}})}).catch(fail)
 }
 effect(()=>{if(active)refresh().catch(fail)},[active])
 
 effect(()=>{if(!tip)return;const timer=setTimeout(()=>say(''),3100);return()=>clearTimeout(timer)},[tip])
 effect(()=>{if(!panel)return;const m=modal.current;m?.showModal();return()=>m?.close()},[panel])
 effect(()=>{if(bottom.current&&pin.current)bottom.current.scrollTop=bottom.current.scrollHeight},[reply,thread,request,fork,active])
 effect(()=>{if(input.current){input.current.style.height='auto';input.current.style.height=Math.min(130,input.current.scrollHeight+2)+'px'}},[draft,active])
 function hideSide(){if(window.innerWidth<=760)toggle(false)}
 function choose(key:string){select(key);persist(key,light);open('');hideSide();error('')}
 function enter(t:any){
  show(t);if(t)select(t.model);text('');note('');edit(false);branch(undefined);open('');hideSide();error('');pin.current=true
 }
 function go(n:number){open('');studio(n)}
 function sample(s:string[]){note(s[2]);text(s[3]);edit(!!s[2]);error('');requestAnimationFrame(()=>input.current?.focus())}
 function revise(i:number){branch(i);sample(['','',messages[i].notes||'',messages[i].content]);pin.current=true}
 async function send(i=fork,q=draft,n=notes){
  if(busy||!q.trim()||!current)return
  const key=crypto.randomUUID();error('');start(key);answer('');branch(i);text(q);note(n);edit(false);pin.current=true
  try{
   const r=await stream({request:key,model,id:thread?.id,version:thread?.version,question:q,notes:n,...cfg,branch:i},answer)
   start('');answer('');enter(r);await refresh()
  }catch(e){fail(e);if(n)edit(true)}finally{start('');answer('')}
 }
 function manage(){name(thread.title);open('Conversation')}
 function settings(){open('Runner settings')}
 async function exportRows(kind:string){
  const r=await api('chat_examples',{kind})
  download('reggie-'+kind+'-corrections.jsonl',r.map(x=>JSON.stringify(x)).join('\n')+'\n')
 }
 const matched=list.chats.filter(t=>t.title.toLowerCase().includes(filter.trim().toLowerCase()))
 const alert=err&&<div className="s-alert" role="alert"><span>{err}</span><Icon label="Dismiss error" click={()=>error('')}><X/></Icon></div>
 if(!active)return null
 return <div className={'six'+(light?' day':'')+(side?' expanded':'')}>
 {side&&<><button className="s-shade" aria-label="Close navigation" onClick={()=>toggle(false)}/><div className="s-side">
 <div className="s-id"><Face/><div>MODEL LAB<small>REGGIE FOUNDRY</small></div><Icon label="Hide sidebar" click={()=>toggle(false)}><PanelLeft/></Icon></div>
 <button className="s-new" aria-label="New test" disabled={busy} onClick={()=>{enter(null);search('');input.current?.focus()}}><Plus/>New test <span>↗</span></button>
 <button className="s-nav" disabled={busy} onClick={()=>go(0)}><Layers3/>Back to Foundry<ArrowUpRight/></button>
 {list.has_fg4&&<button className="s-nav" disabled={busy} onClick={()=>go(10)}><Activity/>FG4 workspace<ArrowUpRight/></button>}
 <button className="s-nav" disabled={busy} onClick={()=>open('Compare writers')}><GitCompareArrows/>Compare writers</button>
 <button className="s-nav" disabled={busy} onClick={()=>open('Research desk')}><FlaskConical/>Research desk</button>
 <button className="s-nav" disabled={busy} onClick={()=>open('Review queue')}><ClipboardCheck/>Review queue</button>
 <div className="s-kicker">Test history <span>{list.chats.length}</span></div>
 <div className="s-search"><Search/><input type="search" placeholder="Search titles" aria-label="Search titles" value={filter} onChange={e=>search(e.target.value)}/></div>
 <div className="s-history">{matched.length===0&&<small>{filter?'No matching conversations.':'Your tests will appear here.'}</small>}
 {matched.map(t=><button key={t.id} className={t.id===thread?.id?'now':''} title={t.title} disabled={busy} onClick={()=>act(async()=>enter(await api('chat_open',{id:t.id})))}><MessageSquare/><span>{t.title}</span></button>)}</div>
 <div className="s-foot"><button className="s-nav" disabled={busy} onClick={()=>open('Models and storage')}><HardDrive/>Models and storage</button><button className="s-nav" disabled={busy} onClick={()=>open('Health check')}><Activity/>Health check</button><button className="s-nav" disabled={busy} onClick={settings}><Settings2/>Runner settings</button>
 <button className="s-nav" disabled={busy} onClick={()=>{theme(!light);persist(model,!light)}}>{light?<Moon/>:<Sun/>}{light?'Dark mode':'Light mode'}</button>
 <div className="s-stamp">REGGIE FOUNDRY <span>1.6 DEV</span></div></div>
 </div></>}
 <div className="s-main">
 <div className="s-strip" aria-hidden="true">{Array.from({length:10},(_,i)=><span key={i}>MODEL LAB &nbsp; / &nbsp; REGGIE FOUNDRY &nbsp; </span>)}</div>
 <div className="s-bar">
 {!side&&<Icon label="Show sidebar" click={()=>toggle(true)}><PanelLeft/></Icon>}
 <div className="s-picker"><Box/><strong>{current?.name||'Choose model'}</strong><ChevronDown/>
 <select aria-label="Test model" value={current?model:''} disabled={busy} onChange={e=>choose(e.target.value)}>
 {!current&&<option value="" disabled>Choose a model</option>}
 {['FG4','writer','FG3'].map(k=><optgroup key={k} label={k==='FG4'?'FG4 · Local research previews':k==='writer'?'Local writers':'FG3 · Experimental prose'}>{list.models.filter(m=>m.kind===k).map(m=><option key={m.id} value={m.id}>{m.name} · {m.precision||m.source}</option>)}</optgroup>)}</select></div>
 <div className="s-live"><i/> LOCAL</div>
 {thread&&<Icon label="Conversation options" click={manage} disabled={busy}><Ellipsis/></Icon>}
 <Icon label="Model controls" click={settings} disabled={busy}><SlidersHorizontal/></Icon></div>
 <div className={'s-body'+(fresh?' s-start':'')} ref={bottom} onScroll={e=>{let z=e.currentTarget;pin.current=z.scrollHeight-z.clientHeight-z.scrollTop<64}}>
 {fresh?<div className="s-home">
 <div className="s-hero"><Face/><div className="s-title"><span className="s-label">100% LOCAL</span><h1>{fg4?'Test FG4':writer?'Test a specialist':'Test FG3'}<span>.</span></h1></div></div>
 <p>{fg4?'Try a short question or attach a note. FG4 is a 508M research preview. It can confuse details or invent answers.':current?.compact?'Ask about two facts in the same note. Try changing just the question and see which detail Reggie copies.':current?.reader?'Give Reggie one fact per line. Ask about a place, a measurement or a correction. Define unfamiliar terms in the notes.':writer?'Choose a reading or attach your own notes. Ask about one person at a time.':'Try a prompt on FG3. These experimental checkpoints can produce incorrect or repetitive text.'}</p>
 <div className="s-list">{(fg4?fg4Prompts:current?.compact?latest:current?.reader?readerPrompts:writer?measurements:prose).map((s,i)=><button key={i} onClick={()=>sample(s)}><span className="s-number">0{i+1}</span><div><strong>{s[0]}</strong><small>{s[1]}</small></div><ArrowUpRight/></button>)}</div>
 </div>:<div className="s-log">
 {rows.map((m,i)=><div className={'s-msg '+m.role} key={i}>
 <div className="s-author">{m.meta?<><Face/> {list.models.find(l=>l.id===m.meta.model)?.name||m.meta.model} <small>{m.meta.engine||m.meta.backend} · {m.meta.first_ms} ms{m.meta.kind==='FG4'&&<> · {m.meta.precision} · {m.meta.tokens_per_second} tok/s{m.meta.source_copy?' · Notes':''}</>}</small></>:'You'}</div>
 {m.notes&&<details open className="s-evidence"><summary>Source notes</summary>{m.notes}</details>}
 <div className="s-text">{m.content||'No text returned.'}</div>
 {m.meta?.copied_lines?.length>0&&<Copied lines={m.meta.copied_lines} source={sourceOf(rows.slice(0,i))}/>}
 {m.meta?.warning&&<div className="s-hint">{m.meta.warning}</div>}
 <div className="s-tools">
 <Icon label="Copy message" click={()=>navigator.clipboard.writeText(m.content).then(()=>say('Message copied.')).catch(fail)}><Copy/></Icon>
 {m.meta?<><Icon label="Regenerate in new test" disabled={busy} click={()=>send(i-1,messages[i-1].content,messages[i-1].notes||'')}><RotateCcw/></Icon>
 <Icon label="Review correction" disabled={busy} click={()=>{correct(m.content);check(false);index(i);open('Review correction')}}><ClipboardCheck/></Icon>
 <details><summary>{m.meta.completion_tokens} tokens · {m.meta.stop}</summary><div>First token {m.meta.first_ms} ms · Load {m.meta.load_ms} ms · {m.meta.tokens_per_second} tok/s<br/>{m.meta.prompt_tokens} input tokens · {m.meta.cache_hit?'Warm':'Cold'} · SHA-256 {m.meta.sha256}</div></details></>:
 <Icon label="Edit in new test" disabled={busy} click={()=>revise(i)}><GitBranch/></Icon>}</div></div>)}
 {request&&<><div className="s-msg user"><div className="s-author">You</div><div className="s-text">{draft}</div></div><div className="s-msg assistant"><div className="s-author"><Face/>{current?.name}</div><div aria-live="polite" className="s-text">{reply||'Running locally…'}<span className="s-cursor"/></div></div></>}
 </div>}</div>
 <div className="s-dock">
 {!panel&&alert}
 {tip&&<div role="status" className="s-hint">{tip}</div>}
 {fork!=null&&!request&&<div className="s-fork"><GitBranch/>Sending creates a new test. The original stays saved.<Icon label="Cancel edit" click={()=>enter(thread)}><X/></Icon></div>}
 <div className="s-composer">
 {!request&&editNotes&&<div className="s-notes">
 <div className="s-line"><label htmlFor="source-notes">Source notes</label><Icon label="Import text file" click={()=>upload.current.click()}><Upload/></Icon><Icon label="Find in reference" click={()=>open('Local reference')}><Search/></Icon><Icon label="Clear attachment" click={()=>{note('');edit(false)}}><X/></Icon></div>
 <textarea id="source-notes" rows={3} placeholder={fg4?'FG4 uses only these notes and your question for this reply.':'One fact per line. New notes replace earlier notes.'} value={notes} onChange={e=>note(e.target.value)}/></div>}
 <input hidden type="file" accept=".txt,.md,text/plain" ref={upload} onChange={async e=>{const f=e.currentTarget.files?.[0];e.currentTarget.value='';if(f)try{if(f.size>64000)throw Error('Choose a shorter text excerpt.');const data=await f.text();if(data.length+notes.length>=16000)throw Error('Use fewer than 16,000 characters.');note((notes+'\n'+data).trim())}catch(e){fail(e)}}}/>
 <textarea aria-label="Test prompt" rows={1} ref={input} placeholder={writer?(inherited?'Ask another question about the notes…':current?.reader?'Ask about your notes…':'Ask about a reading…'):'Test prompt…'} value={request?'':draft} disabled={busy} onChange={e=>text(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();send()}}}/>
 <div className="s-line"><button disabled={busy} className={'s-attach'+(editNotes||notes?' attached':'')} onClick={()=>edit(!editNotes)}><Paperclip/>{editNotes?'Hide notes':notes?'Notes attached':inherited?'Replace notes':'Attach notes'}</button>
 <span className="s-info">{current?.reader?'Reader · CPU':writer?'Measurement writer · CPU':(fg4?'FG4':'FG3')+' · '+(cfg.device==='auto'&&list.training?'CPU while training':cfg.device)}</span>
 {request?<button className="s-send" title="Stop reply" aria-label="Stop reply" onClick={()=>api('chat_stop',{id:request}).catch(fail)}><Square/></button>:<button className="s-send" title="Send message" aria-label="Send message" disabled={!draft.trim()||busy||!current} onClick={()=>send()}><ArrowUp/></button>}</div></div>
 <div className="s-disclaimer">Experimental model. Check answers against your source.<span>Shift + Enter for a new line</span></div>
 </div></div>
 {panel&&<dialog ref={modal} className="s-dialog" onCancel={e=>{e.preventDefault();if(!waiting)open('')}} onClick={e=>{if(e.target===modal.current&&!waiting)open('')}}>
 <div className="s-page"><div className="s-line"><h2>{panel}</h2><Icon label="Close dialog" disabled={waiting} click={()=>{open('');error('')}}><X/></Icon></div>{alert}
 {panel==='Review queue'&&<ReviewQueue state={queue} update={setQueue} choose={(r:any)=>{enter(null);choose('sequence-632');setQueue({...queue,visited:{...queue.visited,[r.key]:true}});sample(['','',r.evidence.join('\n'),r.question])}}/>}
 {panel==='Compare writers'&&<Compare models={list.models} model={model} notes={notes} question={draft} rows={rows}/>}
 {panel==='Health check'&&<Health/>}
 {panel==='Models and storage'&&<Storage models={list.models} current={model} waiting={waiting} lock={wait} saved={async(key?:string)=>{if(key)choose(key);else await refresh()}}/>}
 {panel==='Research desk'&&<Research choose={choose} go={go}/>}
 {panel==='Conversation'&&<>
 <label>Title<input value={title} maxLength={100} onChange={e=>name(e.target.value)}/></label>
 <button className="s-solid" disabled={busy||!title.trim()} onClick={()=>act(async()=>{show(await api('chat_rename',{id:thread.id,version:thread.version,title}));open('');await refresh()})}><Pencil/>Rename</button>
 <button className="s-link" onClick={()=>download('conversation-'+thread.id+'.json',JSON.stringify(thread,null,2))}><FileDown/>Save chat with notes</button>
 <button className="s-link" disabled={busy} onClick={()=>open('Delete chat?')}><Trash2/>Delete conversation</button></>}
 {panel==='Delete chat?'&&<><p>Delete “{thread.title}” from this project? Previously approved examples stay in the correction library.</p>
 <button className="s-solid" disabled={busy} onClick={()=>act(async()=>{await api('chat_delete',{id:thread.id,version:thread.version,confirm:true});enter(null);await refresh()})}>Delete chat</button></>}
 {panel==='Review correction'&&<>
 <p>Save one approved training example. This keeps the original chat and never starts training. {messages[at].meta.kind!=='writer'?'Only the last prompt and your answer go into this example. Make sure the prompt stands on its own.':messages[at].meta.network==='reader'?'Use an exact phrase from the notes followed by a period, a complete measurement or "Unknown."':'Keep the exact name, value, sign and unit, or use the exact reply “Unknown.”'}</p>
 <div className="s-text">{messages[at-1].notes||''}{'\n'}{messages[at-1].content}</div>
 <label>Reviewed answer<textarea value={fix} rows={3} onChange={e=>{correct(e.target.value);check(false)}}/></label>
 <label className="s-check"><input type="checkbox" checked={checked} onChange={e=>check(e.target.checked)}/>I checked the facts and have permission to train on this example.</label>
 <button className="s-solid" disabled={busy||!checked||!fix.trim()} onClick={()=>act(async()=>{let a=await api('chat_correct',{id:thread.id,at,answer:fix,checked});await refresh();open('');say(a.duplicate?'Already saved.':'Saved. Export corrections from Runner settings.')})}><Check/>Save example</button></>}
 {panel==='Local reference'&&<>
 <p>Search the private notes in Training Studio. Choose an excerpt to add to your message.</p>
 <div className="s-line"><input type="search" placeholder="Find a phrase" aria-label="Find a phrase" value={query} onChange={e=>find(e.target.value)}/><button className="s-solid" disabled={!query.trim()||busy} onClick={()=>act(async()=>results(await api('search',{q:query})))}><Search/>Find</button></div>
 {refs?.length===0&&<p>No matching notes.</p>}{refs?.map((r,i)=><button key={i} className="s-link" onClick={()=>{note((notes+'\n'+r.text).trim());open('')}}><Plus/><div>{r.text}<small>{r.name} · line {r.line}</small></div></button>)}</>}
 {panel==='Runner settings'&&<>
 <div className="s-kicker">Selected model</div>
 <h3>{current?.name||'Unavailable'}</h3><p>{current?.reader?'Reader copies short fields and measurements on CPU. Follow-up questions use the most recent notes. Copied words alone do not prove that a reply is right.':writer?'Writers copy measurements from notes on CPU. They use greedy decoding. Follow-up questions reuse the latest notes.':fg4?'FG4 uses up to 1,024 tokens including the reply. Attach notes to turn on learned copying for that turn. Notes replace prior history for the answer. Auto uses CPU during training.':'FG3 uses recent messages that fit its context. Use zero temperature for greedy decoding.'}</p>
 <div className="s-config">
 <label>Model device<select value={cfg.device} onChange={e=>config({...cfg,device:e.target.value})}>{['auto','cpu','cuda'].map(t=><option key={t}>{t}</option>)}</select></label>
 {([['max_tokens','Token limit',1,512,1],['temperature','Temperature',0,2,.05],['top_k','Top K',1,2046,1],['seed','Seed',0,2147483647,1]] as any[]).map(([k,label,min,max,step])=><label key={k}>{label}<input type="number" min={min} max={max} step={step} value={cfg[k]} onChange={e=>config({...cfg,[k]:e.target.value===''?'':Number(e.target.value)})} onBlur={()=>config({...cfg,[k]:Math.min(max,Math.max(min,step===1?Math.floor(cfg[k]):Number(cfg[k])))})}/></label>)}</div>
 {list.loaded&&<button className="s-link" disabled={busy} onClick={()=>act(async()=>{await api('chat_unload');await refresh()})}><Cpu/>Unload {list.loaded}</button>}
 <div className="s-kicker">Import model</div>
 <p>Copy a compatible FG4, FG3 or Writer 3–7 checkpoint into this project. Foundry checks the file before adding it to chat.</p>
 <div className="s-line"><input aria-label="Path to .reggie" value={path} onChange={e=>file(e.target.value)} placeholder="Full path to a .reggie file"/><button className="s-solid" disabled={!path.trim()||busy} onClick={()=>act(async()=>{const r=await api('chat_register',{path});await refresh();file('');choose(r.id)})}>{waiting?'Working…':'Verify & add'}</button></div>
 <div className="s-kicker">Approved examples</div>
 <p>Load approved Reader examples in Writer lab under Train and My examples. You can also export JSONL for review.</p>
 {['reader','writer','FG3','FG4'].map(k=><button key={k} disabled={!list.counts[k]||busy} className="s-link" onClick={()=>act(()=>exportRows(k))}><FileDown/>{k==='reader'?'Reader lessons':k==='writer'?'Writer lab':k==='FG4'?'FG4':'Data Studio'} · {list.counts[k]||0} approved</button>)}
 </>}
 </div></dialog>}</div>
}

function ReviewQueue({state:store,update,choose}:any){
 const {raw,result,visited}=store
 const [busy,wait]=state(false),[err,error]=state('')
 const ingest=ref<HTMLInputElement>()
 function reset(value:string){update({raw:value,result:null});error('')}
 async function run(){
  wait(true);error('')
  try{update({raw,result:await api('chat_queue',{raw}),visited:{}})}
  catch(e){error(e.message)}finally{wait(false)}
 }
 return <>
 <p>Choose which measurements to review first. Three writers compare replies locally. Flags can be wrong. Every fifth slot checks an unflagged example when one is available.</p>
 {!result?<><label>Notes and questions<textarea aria-label="Review input" rows={7} value={raw} disabled={busy} onChange={e=>reset(e.target.value)} placeholder="Paste notes with a question on the last line. Leave a blank line between examples."/></label>
 <p>Use up to 128 examples. JSONL accepts only evidence and question. Use material you can share with this project. Keep tests and private details out.</p>
 <input ref={ingest} hidden type="file" accept=".txt,.md,.jsonl" onChange={async e=>{
  const f=e.currentTarget.files?.[0];e.currentTarget.value=''
  if(f)try{if(f.size>524288)throw Error('Use a file up to 512 KiB.');reset(await f.text())}catch(e){error(e.message)}
 }}/>
 <div className="s-line"><button className="s-solid" disabled={busy||!raw.trim()} onClick={run}>{busy?'Checking…':'Rank examples'}</button>
 <button disabled={busy} onClick={()=>ingest.current.click()}><Upload/>File</button>
 <button disabled={busy} onClick={()=>reset(measurements.map(s=>s[2]+'\n'+s[3]).concat(measurements[1][2]+'\nWhat did Ara record first?').join('\n\n'))}>Try sample</button></div>
 {err&&<div role="alert" className="s-alert">{err}</div>}</>:<>
 <div className="s-kicker">{result.flagged} flagged · {result.rows.length} unique · {result.duplicates} repeats</div>
 <p>Open an example to try it in a new test. Use Review correction on the reply to save a checked answer. Your queue lasts until you close this window.</p>
 <div className="s-line"><button onClick={()=>reset(raw)}>Edit inputs</button><button onClick={()=>download('review-drafts.jsonl',result.rows.map(r=>JSON.stringify({evidence:r.evidence,question:r.question,answer:'',review:'pending',review_reasons:r.warnings})).join('\n')+'\n')}><FileDown/>Export unlabeled</button></div>
 {result.rows.map((r,i)=><div className="s-review" key={r.key}>
 <div className="s-hint">{i+1} · {r.warnings.join(' · ')||'Spot check'}</div>
 <div className="s-text">{r.evidence.join('\n')}<br/><strong>{r.question}</strong></div>
 <details><summary>Show raw replies</summary>{r.predictions.map((o,j)=><p key={j}>{result.models[j]} · {o.reply||'Empty'} ({o.stop})</p>)}</details>
 <button className="s-link" onClick={()=>choose(r)}>{visited?.[r.key]?<Check/>:<ArrowUpRight/>}Open in new test</button>
 </div>)}</>}
 </>
}
