import React,{useState as state,useEffect as effect,useRef as ref} from 'react'
import {api,Tag,Field,num} from './ui'
import {Play,BookOpen,FlaskConical,Check,FileText,Plus,ArrowRight,Download,RefreshCw,Square,ArrowLeft,RotateCcw,ShieldCheck} from 'lucide-react'

const running=(r:any)=>r&&['starting','preparing','training','evaluating'].includes(r.state)
export function useLessons(fail:any){
 const [jobs,set]=state<any[]>([])
 const epoch=ref(0)
 function reload(){
   let n=++epoch.current
   api('practice_list').then(x=>{if(epoch.current===n)set(x)}).catch(fail)
 }
 const active=jobs.some(running)
 effect(()=>{reload();let timer=setInterval(reload,active?1150:6800);return()=>{clearInterval(timer);epoch.current++}},[active])
 function include(r:any){epoch.current++;set(old=>[r,...old.filter(v=>v.id!==r.id)])}
 return {jobs,reload,active,include}
}

const defaults={kind:'course',device:'cpu',source:'context-631',steps:240,seed:631,expanded:true,protect:true,phrases:true,broadcast:true,origin:'',rights:'',raw:''}
const exampleRows=[
 {evidence:['Orla logged -3.20 mV.','Theo logged +6.10 mV.'],question:'What did Orla log?',answer:'Orla recorded -3.20 mV.',review:'ai-approved',split:'train'},
 {evidence:['Orla logged -3.20 mV.','Theo logged +6.10 mV.'],question:'What did Theo log?',answer:'Theo recorded +6.10 mV.',review:'ai-approved',split:'train'},
 {evidence:['Gail measured 84.00 °C.','Jules measured 81.20 °C.'],question:'Which reading belongs to Gail?',answer:'Gail recorded 84.00 °C.',review:'ai-approved',split:'dev'},
 {evidence:['Gail measured 84.00 °C.','Jules measured 81.20 °C.'],question:'Which reading belongs to Dev?',answer:'Unknown.',review:'ai-approved',split:'dev'}
].map(x=>JSON.stringify(x)).join('\n')
function dl(name:string,blob:Blob){
 const url=URL.createObjectURL(blob),a=document.createElement('a')
 a.download=name;a.href=url;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000)
}
const empty={notes:'',q:'',answer:'',part:'train',ok:false}
export function TrainPane({s,stats,fail,notify,lessons,job,template,source}:any){
 const [cfg,configure]=state<any>({...defaults,source}),[pending,lock]=state(false),[error,warn]=state(''),[preview,show]=state<any>()
 const [row,edit]=state<any>(empty)
 const epoch=ref(0)
 function set(up:any){
   epoch.current++;warn('');show(null);configure((old:any)=>({...old,...up}))
 }
 effect(()=>{
    if(template?.prompt){
       set({kind:'custom',protect:false,source:template.source,origin:'',rights:''})
       edit({...empty,notes:template.prompt.lines,q:template.prompt.q})
    }else if(template?.recipe){
       const v=template.recipe
       set({...defaults,...v,...(v.kind==='course'?{origin:'',rights:''}:{})});edit(empty)
    }
    else if(template?.source)set({source:template.source,seed:Number(template.source.split('-')[1])})
 },[template])
 const course=cfg.kind==='course',readerMode=cfg.source.startsWith('reader-')
 async function approved(){
    if(n||pending)return
    const stamp=epoch.current
    warn('');lock(true)
    try{
       const rows=await api('chat_examples',{kind:'reader'})
       if(stamp!==epoch.current)return
       if(!rows.length)throw Error('Review a Reader reply in chat before loading examples.')
       if(rows.length>1000)throw Error('Export your corrections from Runner settings and select up to 1,000 rows.')
       set({raw:rows.map(r=>JSON.stringify(r)).join('\n'),source:'reader-7',seed:633,steps:10,origin:'Reviewed local corrections',rights:'Confirmed during review',protect:false})
    }catch(e){warn(e.message)}finally{lock(false)}
 }
 const n=cfg.raw.split('\n').filter((x:string)=>x.trim()).length
 function add(){
   let item=JSON.stringify({evidence:row.notes.split(/\r?\n/).map((s:string)=>s.trim()).filter(Boolean),question:row.q.trim(),answer:row.answer.trim(),review:'human-approved',split:row.part})
   set({raw:[cfg.raw.trim(),item].filter(Boolean).join('\n')});edit({...empty,part:row.part})
 }
 async function act(start:boolean){
   const stamp=epoch.current
   lock(true);warn('')
   try{
     if(start){
       const x=await api('practice_train',{...cfg,confirm:true,fingerprint:preview.fingerprint})
       show(null);lessons.include(x);job(x.id)
     }else{
       const p=await api('practice_preview',cfg)
       if(epoch.current===stamp)show(p)
     }
   }catch(e:any){warn(e.message)}finally{lock(false)}
 }
 const blocked=lessons.active||s.busy||s.queue.length>0
 return <div className="labgrid lesson" data-testid="lesson-pane"><section>
 <article><h2>Choose a lesson</h2>
 <div className="modecards">{[['course','Revisions & names','1,024 synthetic examples',BookOpen],['custom','My examples','Write or import JSONL',FileText]].map(([key,name,hint,I]:any)=>
 <button key={key} aria-pressed={cfg.kind===key} onClick={()=>{if(key!==cfg.kind)set({kind:key,protect:key==='course',...(readerMode&&key==='course'?{source:'context-631',seed:631}:{})})}}><I/><b>{name}</b><small>{hint}</small></button>)}</div>
 {course?<><p>Train on signed changes, two-word names, missing readings and conflicting records. Each batch combines 16 practice examples with 16 familiar readings.</p>
 <div className="teachsample"><small>Only the decision changes</small><p>Lin recorded 9.35 mV. For Lin, the change to 9.50 mV was…</p>
 <div><b>Approved</b><ArrowRight/>Lin recorded 9.50 mV.</div><div><b>Rejected</b><ArrowRight/>Lin recorded 9.35 mV.</div></div>
 <p>The example illustrates the task. Scoring includes unfamiliar words, negation and questions about the original value.</p></>:<>
 <div className="between"><h3>Practice data</h3><div className="row">
 <label className="btn"><FileText/>Load JSONL<input aria-label="Import writer data" hidden type="file" accept=".jsonl,.txt" onChange={async e=>{
   const f=e.target.files?.[0];if(f){if(f.size>524288){warn('Keep the file under 512 KiB.');return}
   try{let text=await f.text();set({raw:[cfg.raw.trim(),text.trim()].filter(Boolean).join('\n'),origin:'',rights:''})}catch(x){fail(x)}e.target.value=''}
 }}/></label>
 <button disabled={n>0} onClick={()=>set({raw:exampleRows,origin:'Foundry sample',rights:'Synthetic examples',steps:20})}>Load sample</button></div></div>
 <button disabled={n>0||pending} onClick={approved}><FileText/>Load reviewed Reader chats</button>
 <details className="addrow" open={!!template?.prompt}><summary>Write one example</summary>
 <Field label="One evidence record per line"><textarea rows={3} value={row.notes} onChange={e=>edit({...row,notes:e.target.value,ok:false})}/></Field>
 <Field label="Training question"><input value={row.q} onChange={e=>edit({...row,q:e.target.value,ok:false})}/></Field>
 <Field label="Correct reply"><input placeholder="Lin recorded 9.35 mV." value={row.answer} onChange={e=>edit({...row,answer:e.target.value,ok:false})}/></Field>
 <label className="tick"><input type="checkbox" checked={row.ok} onChange={e=>edit({...row,ok:e.target.checked})}/>I checked this answer against the notes.</label>
 <div className="between"><select className="short" aria-label="Example purpose" value={row.part} onChange={e=>edit({...row,part:e.target.value})}><option value="train">Train</option><option value="dev">Check only</option></select>
 <button disabled={!row.ok||!row.notes.trim()||!row.q.trim()||!row.answer.trim()} onClick={add}><Plus/>Add row</button></div></details>
 <Field label={'Lesson JSONL · '+n+' rows'}><textarea rows={5} className="jsonlines" value={cfg.raw} spellCheck={false} onChange={e=>set({raw:e.target.value})} placeholder="Add a row above or paste reviewed examples here."/></Field>
 <div className="between"><button disabled={!n} onClick={()=>dl('measurement-lesson.jsonl',new Blob([cfg.raw+'\n'],{type:'application/x-ndjson'}))}><Download/>Save JSONL</button><small>Up to 1,000 rows · 512 KiB</small></div>
 <p>Use evidence, question, answer and review. Answers follow “Lin recorded 9.35 mV.” or “Unknown.” Reader also accepts a short source phrase ending with a period. Review must be ai-approved or human-approved. Set split to dev for checks only. Exclude private or sealed material.</p>
 <div className="pair"><Field label="Data origin"><input maxLength={200} placeholder="Lab exercise" value={cfg.origin} onChange={e=>set({origin:e.target.value})}/></Field><Field label="Permission"><input maxLength={200} placeholder="My own data" value={cfg.rights} onChange={e=>set({rights:e.target.value})}/></Field></div>
 </>}
 </article>
 <article><h2>Training settings</h2>
 <div className="pair"><Field label="Starting writer"><select value={cfg.source} onChange={e=>set({source:e.target.value,seed:e.target.value==='reader-7'?633:+e.target.value.split('-')[1]})}>{!course&&<option value="reader-7">Reader 7 · Compact</option>}{!course&&[631,632,633].map(seed=><option key={seed}>reader-{seed}</option>)}{Object.keys(stats.results).sort().map(k=><option key={k}>{k}</option>)}</select></Field>
 <Field label="Compute device"><select value={cfg.device} onChange={e=>set({device:e.target.value})}><option value="cpu">CPU</option></select></Field></div>
 <div className="pair"><Field label="Updates"><input type="number" min={1} max={600} value={cfg.steps} onChange={e=>set({steps:+e.target.value})}/></Field>
 <Field label="Training seed"><input type="number" min={0} max={2147483647} value={cfg.seed} onChange={e=>set({seed:+e.target.value})}/></Field></div>
 <details className="addrow"><summary>Learning options</summary>
 {readerMode?<p>Reader learns from 16 of your examples plus 16 familiar readings per update. Start with a few updates and compare results before using your copy.</p>:([['expanded','Learn eight distinct decision words'],['broadcast','Share the decision word across its line'],['phrases','Group adjacent title-case words'],...(course?[['protect','Keep the starting network for ordinary readings']]:[])]).map(([k,t])=><label className="tick" key={k}><input type="checkbox" disabled={k==='broadcast'&&!cfg.expanded} checked={cfg[k]&&(k!=='broadcast'||cfg.expanded)} onChange={e=>set({[k]:e.target.checked})}/>{t}</label>)}
 {!readerMode&&<p>Protected lessons use the tuned network when the evidence includes a known decision word. Other requests use the original network with the selected tokenizer. Custom lessons always use the tuned network. The eight decision words are approved, rejected, accepted, declined, authorized, denied, confirmed and refused.</p>}
 </details></article></section><section>
 <article className="lessoncheck"><div className="between"><h2>Review before training</h2><Tag v={preview?'verified':'draft'}/></div>
 <div className="kv">{Object.entries({'Parent':cfg.source,'Batch size':'16 + 16','Training draws':num(cfg.steps*32),'Device':cfg.device.toUpperCase()}).map(([k,v])=><div key={k}><small>{k}</small><b>{v}</b></div>)}</div>
 {error&&<div className="warn" role="alert">{error}</div>}
 {!preview?<><p>Preview checks labels, source values and reserved prompts. Your training copy is created only after confirmation. Small lessons repeat often.</p>
 <button className="primary" disabled={pending||(!course&&!n)} onClick={()=>act(false)}><ShieldCheck/>{pending?'Checking lesson…':'Preview writer lesson'}</button></>:
 <><div className="row"><b>{num(preview.plan.training_rows)} training rows</b><span>{preview.labels} labels</span><span>{preview.holds} unknown</span></div>
 <h3>First training example</h3><pre>{preview.sample[0].evidence.join('\n')}</pre><p className="copy">{preview.sample[0].question}</p><strong>{preview.sample[0].target}</strong>
 <p>{num(Object.values(preview.checks).reduce((a:any,v:any)=>a+v,0))} separate evaluation prompts, including {preview.plan.custom_dev} of your own. The report and the training data stay in this project.</p>
 {preview.plan.training_rows<32&&<p className="warn">Tiny lesson. Repeated examples can be memorized.</p>}
 <small>Lesson digest · {preview.fingerprint.slice(0,16)}</small>
 <p>The new .reggie file stays separate. Closing the window leaves this short run active. Stopping discards unfinished weights.</p>
 <button className="primary" disabled={pending||blocked} onClick={()=>act(true)}><Play/>{pending?'Starting…':'Confirm and train a copy'}</button></>}
 {blocked&&<p>A worker or queue is active. Wait until it finishes before starting another lesson.</p>}
 </article><article><h2>What a win looks like</h2><p>Compare both answers in each pair. Watch for lost precision, incorrect changes and confident guesses. Check previous skills even if training loss falls.</p><button onClick={notify}>View saved writers <ArrowRight/></button></article>
 </section></div>
}


export function pretty(j:any){
 return j.bundled?'Revision · '+j.plan.seed:(j.plan.kind==='custom'?'Custom':'Lesson')+' · '+j.id.slice(-7)
}
const names:any={binding:'Multiple facts',missing:'Missing information',after:'Field check',fresh:'New wordings',manual:'Hand-written pairs',revisions:'Course check',transfer:'Unfamiliar language',previous:'Earlier readings',stress:'Mixed stress',custom:'My dev examples'}
function fmt(a:number,b:number){return b?a+' / '+b:'—'}
function CompareReport({report,job,open}:any){
 const [key,pick]=state(report.tests.custom?'custom':'transfer')
 const [filter,filterTo]=state('all'),[index,move]=state(0)
 const run=report.tests[key],a=run.parent.score,b=run.candidate.score
 const data=run.cases.map((r:any,i:number)=>{
    const left=run.parent.replies[i],right=run.candidate.replies[i]
    let l=left.reply===r.target&&left.stop==='eos',h=right.reply===r.target&&right.stop==='eos'
    return {item:r,left,right,status:l?h?'both':'lost':h?'gained':'neither',correct:h}
 })
 const available=data.filter((v:any)=>filter==='all'||filter==='errors'&&!v.correct||v.status===filter)
 const active=available[index]
 function choose(key:string){pick(key);move(0);filterTo('all')}
 return <><article className="suite"><div className="between"><h2>Parent and candidate</h2>
 <button onClick={()=>dl(job.id+'.json',new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))}><Download/>Save report</button></div>
 <p>Each check uses the same prompts for both models. The candidate must get both replies right to pass a pair. Custom rows without pair IDs count individually.</p>
 <div className="suiteRows"><div><span>Prompt set</span><b>Parent</b><b>Candidate</b></div>
 {Object.entries(report.tests).sort(([k],[j])=>k==='custom'?-1:j==='custom'?1:0).map(([name,t]:any)=>{
    const x=t.parent.score,y=t.candidate.score
    return <button key={name} aria-pressed={key===name} onClick={()=>choose(name)}><span>{names[name]}<small>{x.total?'Complete pairs':'Exact replies'}</small></span>
    <b>{x.total?fmt(x.pairs,x.total):fmt(x.exact,x.n)}</b><b>{y.total?fmt(y.pairs,y.total):fmt(y.exact,y.n)}</b></button>})}</div>
 <h3>{names[key]} by skill</h3>
 <div className="subscores">{Object.entries(b.skills).map(([n,t]:any)=><div className="skill" key={n}><span>{n}</span><span>{fmt(a.skills[n].both,t.total)}</span><b>{fmt(t.both,t.total)}</b></div>)}
 <div className="skill"><span>Supported answers</span><span>{fmt(a.supported,a.answers)}</span><b>{fmt(b.supported,b.answers)}</b></div>
 <div className="skill"><span>Correctly withheld</span><span>{fmt(a.withheld,a.holds)}</span><b>{fmt(b.withheld,b.holds)}</b></div></div>
 {key==='transfer'&&<p>Eight scenarios repeat across six types of wording. Negation, unfamiliar decisions and questions about old readings are deliberately difficult.</p>}
 {key==='revisions'&&<p>These are generated checks with different names, units and sentences. The decision vocabulary is familiar.</p>}
 {key==='custom'&&<p>Only your dev examples appear here. No supplied answer enters either model during evaluation.</p>}
 </article>
 <article className="examples"><div className="between"><h2>Inspect replies</h2>
 <select aria-label="Writer outcome" className="short" value={filter} onChange={e=>{move(0);filterTo(e.target.value)}}>{Object.entries({all:'All',errors:'Candidate errors',gained:'Gains',lost:'Losses',both:'Both correct',neither:'Neither correct'}).map(([k,t])=><option key={k} value={k}>{t}</option>)}</select></div>
 {active?<><div className="between"><div className="row"><button aria-label="Previous reply" disabled={!index} onClick={()=>move(index-1)}><ArrowLeft/></button><small>{index+1} of {available.length} · {active.item.skill}</small><button aria-label="Next reply" disabled={index+1>=available.length} onClick={()=>move(index+1)}><ArrowRight/></button></div><Tag v={active.status}/></div>
 <pre>{active.item.evidence.join('\n')}</pre><p className="copy">{active.item.question}</p><b>Expected · {active.item.target}</b>
 <div className="pair">{['left','right'].map(k=><div key={k} className="replybox"><small>{k==='left'?'Parent':'Candidate'} · {active[k].stop}{active[k].route?' · '+active[k].route:''}</small><div>{active[k].reply||'—'}</div></div>)}</div>
 {job.state==='complete'&&<button className="primary" onClick={()=>open(job,active.item)}>Try this prompt <ArrowRight/></button>}</>:<p>No replies match this filter.</p>}</article></>
}

export function SavedPane({lessons,keyId,change,open,repeat,fail}:any){
 const {jobs}=lessons
 const job=jobs.find((j:any)=>j.id===keyId)||jobs[0]
 const [info,set]=state<any>(),[busy,lock]=state(false)
 const id=job?.id,stage=job?.state
 effect(()=>{
   let live=true;set(null)
   if(stage==='complete'||stage==='report only')api('practice_report',{id}).then(x=>{if(live)set({id,data:x})}).catch(fail)
   return()=>{live=false}
 },[id,stage])
 if(!job)return <article><p>No saved writers in this project.</p></article>
 const report=info?.id===id&&info.data
 async function doAction(op:string){
   lock(true)
   try{
     let v=await api('practice_'+op,{id})
     if(op==='download'){
       const bytes=Uint8Array.from(atob(v.bytes),c=>c.charCodeAt(0))
       const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(n=>n.toString(16).padStart(2,'0')).join('')
       if(digest!==v.sha256)throw Error('Downloaded writer failed the integrity check.')
       dl(id+'.reggie',new Blob([bytes],{type:'application/octet-stream'}))
     }
     if(op==='recipe')repeat(v)
     if(op==='cancel')lessons.reload()
   }catch(e){fail(e)}finally{lock(false)}
 }
 const trace=job.trace||[],plan=job.plan
 const max=Math.max(.00001,...trace.map((v:any)=>v.loss))
 const xy=trace.map((t:any)=>[Math.max(1,t.step*309/plan.steps),65-60*t.loss/max].join(',')).join(' ')
 return <><article><div className="between"><div><h2>{job.bundled?'Included writer':'Project writer'}</h2><small>{job.bundled?'Trained on RTX 3080':new Date(job.created*1000).toLocaleString()}</small></div>
 <select aria-label="Saved writer" className="historyPick" value={id} onChange={e=>change(e.target.value)}>{jobs.map((j:any)=><option key={j.id} value={j.id}>{pretty(j)} · {j.state}</option>)}</select></div></article>
 <div className="labgrid"><section>
 <article><div className="between"><h2>{pretty(job)}</h2><Tag v={stage}/></div>
 <div className="progress"><i style={{width:Math.min(100,100*job.step/plan.steps)+'%'}}/></div>
 <div className="between"><b>{job.step} / {plan.steps} updates</b><small>{job.seconds!=null?num(job.seconds)+' s training':stage}</small></div>
 {trace.length>1&&<div className="lossline"><small>Batch loss · {trace[0].loss.toPrecision(3)} to {trace[trace.length-1].loss.toPrecision(3)}</small><svg role="img" aria-label="Training loss over updates" viewBox="0 0 310 68"><path d="M0 65H310" stroke="#cddedc"/><polyline points={xy} fill="none" stroke="#037e61" strokeWidth="1.8" strokeLinejoin="round"/></svg></div>}
 {job.error&&<p className="warn">{job.error}</p>}
 {stage==='report only'&&<p>Weights were omitted from this backup. You can inspect replies or repeat the lesson.</p>}
 {running(job)&&<><p>{stage==='evaluating'?'Checking raw replies on CPU.':'Work continues if you leave the page.'} Stopping this short lesson discards its unfinished weights.</p>
 <button disabled={busy} onClick={()=>doAction('cancel')}><Square/>Stop lesson</button></>}
 <div className="kv">{Object.entries({'Starting writer':plan.source,'Device':plan.device.toUpperCase(),'Seed':plan.seed,'Practice rows':num(plan.training_rows),'Scored tokens':num(report?.supervised),'Trainable weights':num(report?.trained_parameters),'Total weights':num(report?.parameters),'Learning rate':plan.lr}).map(([k,v]:any)=><div key={k}><small>{k}</small><b>{v}</b></div>)}</div>
 {stage==='complete'&&<div className="row"><button className="primary" onClick={()=>open(job)}>Use this writer <ArrowRight/></button><button disabled={busy} onClick={()=>doAction('download')}><Download/>Save .reggie</button></div>}
 {!running(job)&&<button className="again" disabled={busy} onClick={()=>doAction('recipe')}><RotateCcw/>Reuse settings</button>}
 <p>{plan.origin} · {plan.rights}</p>
 {job.sha256&&<small className="finger">SHA-256 · {job.sha256}</small>}</article>
 <article><h2>How it works</h2>
 <p>{plan.expanded?(plan.broadcast?'The model shares eight learned decision words across their respective evidence lines.':'Each of eight decision words has its own embedding.'):'The base vocabulary treats decision words as unknown.'} {plan.phrases?'Adjacent title-case words can be copied together.':''}</p>
 <p>{plan.protect?'The export bundles two networks. A recognized decision word in the evidence selects the tuned network. The original network handles everything else.':'One tuned network answers every prompt.'} Evaluation always uses the original parent as the comparison.</p>
 <p>Reports and project backups can contain the examples you entered. Keep them private.</p></article>
 </section><section>{report?<CompareReport key={id} report={report} job={job} open={open}/>:<article><h2>Evaluation</h2><p>{running(job)?'The two writers will be tested on identical prompts once training ends.':stage==='complete'||stage==='report only'?'Reading saved results…':'No result was published.'}</p></article>}</section></div></>
}

