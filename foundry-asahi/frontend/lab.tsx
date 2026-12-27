import React,{useState as state,useEffect as effect,useRef as ref} from 'react'
import {BookOpen,FileText,ArrowRight,Play,FlaskConical,Layers3,ShieldCheck,Activity,Search,Download,RefreshCw,Check,ChevronRight,ArrowUpRight,RotateCcw,ArrowLeft} from 'lucide-react'
import {api,Head,Field,Tile,Tag,useData,ModelSelect,num} from './ui'

import {TrainPane,SavedPane,pretty,useLessons} from './practice'

function download(name:string,data:any){
 const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
 const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000)
}
export function Clinic({cfg,fail}:any){
 const [result,set]=state<any>(),[busy,lock]=state(false)
 const stamp=ref(0)
 effect(()=>{stamp.current++;set(undefined);lock(false)},[cfg])
 async function scan(){
   const id=stamp.current;lock(true)
   try{let r=await api('clinic',cfg);if(id===stamp.current)set(r)}catch(e){if(id===stamp.current)fail(e)}finally{if(id===stamp.current)lock(false)}
 }
 return <div className="clinic">
 <div className="between"><div><h3>Data check</h3><small>Review rows before they enter a lesson.</small></div>
 <button disabled={busy} onClick={scan}><ShieldCheck/>{busy?'Scanning…':'Scan data'}</button></div>
 {result&&<><div className="caps"><Tag v={result.can_train?'eligible':'blocked'}/><b>{num(result.stats.eligible||0)} eligible</b><span>{num(result.stats.excluded||0)} skipped</span><span>{num(result.stats.blocked||0)} blockers</span></div>
 <div className="kv">{Object.entries({'Training windows':num(result.stats.windows||0),'Scored tokens':num(result.stats.scored||0),'Unique labels':result.distinct,'Best constant answer':result.distinct?result.constant+' / '+result.stats.eligible:'—'}).map(([k,x]:any)=><div key={k}><small>{k}</small><b>{x}</b></div>)}</div>
 {Object.keys(result.positions).length>0&&<><h3>First cited line</h3>{['first','middle','last'].map(pos=><div className="barline" key={pos}><span>{pos}</span><meter min={0} max={Math.max(1,result.stats.eligible||1)} value={result.positions[pos]||0}/><b>{result.positions[pos]||0}</b></div>)}</>}
 <div className="scanjournal">{result.issues.map((r:any,i:number)=><div key={i} className="issue"><Tag v={r.level}/><b>{r.kind}</b><small>{r.location}</small><div>{r.detail}</div></div>)}</div>
 <p>Showing up to 120 issues. A scan never changes source files or review labels.</p>
 <button onClick={()=>download('foundry-data-check.json',result)}><Download/>Save report</button></>}
 </div>
}

export function Recovery({run,s,fail,exec}:any){
 const [review,set]=state<any>(),[busy,lock]=state(false)
 async function verify(){lock(true);try{set(await api('recovery',{id:run.id}))}catch(e){fail(e)}finally{lock(false)}}
 const canResume=['error','interrupted','paused'].includes(run.status.state)
 return <article><div className="between"><h2>Recovery</h2><button disabled={busy||s.busy} onClick={verify}><ShieldCheck/>{busy?'Checking…':'Verify snapshots'}</button></div>
 {run.status.events?.map((t:string,i:number)=><p key={i}>{t}</p>)}
 {!review?<p>Check the parent, dataset and both saved states before resuming.</p>:<>
 <p>{review.input_ok?(review.relocated?'Verified inputs. Parent found at its new location.':'Parent and training inputs verified.'):review.input_error}</p>
 {review.slots.map((v:any)=><div key={v.slot} className="slot"><b>{v.slot==='active'?'Latest':'Previous'}</b>
 <small>{v.ok?(v.step?'Update '+v.step:'Digest matches'):v.error}</small><Tag v={v.ok?'verified':'unavailable'}/></div>)}
 {review.selected==='previous'&&<p className="warn">The latest snapshot failed its check. Resume can use the previous one if the training environment matches.</p>}
 {review.selected&&canResume&&<button className="primary" disabled={s.busy} onClick={()=>exec('resume',{id:run.id})}>Resume run</button>}
 <p>Digest checks leave the files unchanged. The worker also checks the training environment when it loads a snapshot.</p></>}
 </article>
}

export function Arena({s,fail}:any){
 const options=useData('batches',fail)
 const [left,L]=state('parent'),[right,R]=state(s.runs.find((r:any)=>r.export)?.id||Object.keys(s.imports)[0]||'previous')
 const [src,input]=state(''),[budget,b]=state(32),[save,keep]=state(false),[busy,lock]=state(false),[result,set]=state<any>(),[filter,f]=state('all'),[history,hist]=state<string[]>([])
 effect(()=>{if(options){input(options.templates.map((v:any)=>JSON.stringify(v)).join('\n'));hist(options.archive)}},[options])
 const rows=src.split(/\r?\n/).filter(s=>s.trim())
 async function run(){lock(true);try{
    const cases=rows.map((line,i)=>{try{return JSON.parse(line)}catch{throw Error('Invalid JSON on row '+(i+1))}})
    const ans=await api('arena',{cases,left,right,limit:budget,save});set(ans);f('all');if(ans.saved)hist(old=>[ans.saved,...old])
 }catch(e){fail(e)}finally{lock(false)}}
 return <><Head name="Checkpoint comparison" sub="Run the same prompts against two FG3 models. Greedy decoding, no retrieval.">
 {history.length>0&&<select className="historyPick" aria-label="Comparison history" value={result?.saved||''} onChange={async e=>{if(e.target.value)try{set(await api('history',{key:e.target.value}));f('all')}catch(x){fail(x)}}}><option value="">Saved comparisons</option>{history.map(k=><option key={k}>{k}</option>)}</select>}</Head>
 <article><div className="pair"><Field label="Left model"><ModelSelect s={s} value={left} set={L}/></Field><Field label="Right model"><ModelSelect s={s} value={right} set={R}/></Field></div>
 <div className="between"><h3>Prompt batch</h3><div className="row">
 <label className="btn"><FileText/>Load JSONL<input hidden type="file" accept=".jsonl,.txt" onChange={async e=>{const file=e.target.files?.[0];if(file){if(file.size>512000){fail('Keep prompt files under 500 KiB.');return}input(await file.text())}}}/></label>
 <button onClick={()=>input(options.templates.map((x:any)=>JSON.stringify(x)).join('\n'))} disabled={!options}><RotateCcw/>Examples</button></div></div>
 <textarea aria-label="Prompt batch" spellCheck={false} rows={6} value={src} onChange={e=>input(e.target.value)} className="jsonlines"/>
 <p>One JSON object per line with prompt, optional expected text and pair ID. Each pair needs two scored prompts. Correct replies must end naturally.</p>
 <div className="between"><div className="row"><select aria-label="Maximum new tokens" className="short" value={budget} onChange={e=>b(+e.target.value)}>{[16,32,64].map(n=><option key={n} value={n}>{n} tokens</option>)}</select>
 <label className="tick"><input type="checkbox" checked={save} onChange={e=>keep(e.target.checked)}/>Save prompts and replies in project</label></div>
 <button className="primary" disabled={busy||s.busy||left===right||!rows.length||rows.length>32} onClick={run}><Play/>{busy?'Comparing…':'Compare '+rows.length+' prompts'}</button></div>
 {left===right&&<p>Choose two different checkpoints.</p>}{rows.length>32&&<p className="warn">Use up to 32 prompts at once.</p>}
 </article>
 {result&&<><div className="between blocktitle"><h2>Comparison results</h2><button onClick={()=>download('foundry-comparison.json',result)}><Download/>Export JSON</button></div>
 <div className="pair">{result.arms.map((arm:any,i:number)=><article key={arm.sha256}><div className="row"><Tag v={i?'right':'left'}/><code>{arm.id}</code></div>
 <div className="measure"><strong>{arm.correct} / {arm.total}</strong><span>exact answers</span></div>
 <div className="kv">{Object.entries({'Whole pairs':arm.both+' / '+arm.pairs,'Distinct replies':arm.distinct,'Token caps':arm.caps,'With repetition':arm.repeated}).map(([k,n]:any)=><div key={k}><small>{k}</small><b>{n}</b></div>)}</div>
 {arm.constant&&<div className="warn">Every reply was identical.</div>}
 <small>{arm.sha256.slice(0,16)} · {result.limit} tokens · {result.device}</small></article>)}</div>
 <article><div className="between"><h2>Raw replies</h2><select aria-label="Filter outcomes" className="short" value={filter} onChange={e=>f(e.target.value)}>{['all','gained','lost','both','neither','unscored'].map(t=><option value={t} key={t}>{t} ({result.outcomes.filter((x:string)=>t==='all'||t===x).length})</option>)}</select></div>
 {result.cases.map((row:any,i:number)=>(filter==='all'||result.outcomes[i]===filter)&&<div className="resultrow" key={i}><div className="row"><Tag v={result.outcomes[i]}/><b>{row.pair||'Prompt '+(i+1)}</b></div><p className="copy">{row.prompt}</p>{row.expected!==null&&<b>Expected · {row.expected}</b>}
 <div className="pair">{result.arms.map((a:any,j:number)=><div className="replybox" key={j}><small>{j?'Right':'Left'} · {a.replies[i].stop} · {a.replies[i].repeat} repeated 4-grams</small><div>{a.replies[i].raw||'∅'}</div></div>)}</div></div>)}</article></>}
 </>
}


const samples=[
 {title:'Two readings',lines:['Nia recorded +21.750 mV.','Tara recorded -31.5 kPa.'],ask:'What did Nia record?'},
 {title:'Missing name',lines:['Iris: 18.000 cm.','Zed: 56.22 mm.'],ask:'What did Ren record?'},
 {title:'Disagreement',lines:['Rhea recorded +14.50 mm.','Rhea recorded +19.50 mm.'],ask:'Give me the reading for Rhea.'},
 {title:'Compound units',lines:['Janine recorded -7.04 N·m.','Basil recorded +9.07 N·m.'],ask:'What did Janine record?'},
 {title:'Reordered',lines:['+997.400 kW was filed by Ari.','-391.075 mV was filed by Lou.'],ask:'Which value was filed by Lou?'}]
const revSamples=['accepted','declined'].map(v=>({title:v==='accepted'?'Approved change':'Refused change',lines:['On file for Inez we found +403.81077 °F.','Review for Inez ended with 670.800 °F being '+v+'.','Vance submitted -949.259 °F.'],ask:'Find the valid measurement associated with Inez.'}))
export function Writer({fail,s}:any){
 const lessons=useLessons(fail)
 const [keyId,changeId]=state(''),[trial,setTrial]=state<any>(),[template,edit]=state<any>()
 const stats=useData('writerstats',fail),examples=useData('writerexamples',fail)
 const [id,model]=state('context-631'),[text,lines]=state(samples[0].lines.join('\n')),[q,ask]=state(samples[0].ask),[result,set]=state<any>(),[busy,lock]=state(false)
 const [compound,units]=state(true),[suite,scope]=state('final')
 const [test,change]=state('final'),[mode,view]=state('all'),[pos,select]=state(0),[tab,show]=state('Try it')
 const epoch=ref(0)
 function reset(){epoch.current++;set(null);lock(false)}
 function example(a:any){reset();lines(a.lines.join('\n'));ask(a.ask)}
 async function run(){
    const token=epoch.current;lock(true)
    try{let r=await api('writer',{model:trial?.id||id,evidence:text.split('\n').filter(v=>v.trim()),question:q,compound});if(token===epoch.current)set(r)}
    catch(e){if(token===epoch.current)fail(e)}finally{if(token===epoch.current)lock(false)}
 }
 if(!stats||!examples)return <p>Loading local weights and test results.</p>
 const selected=stats.results[id],scores=selected.scores[test]
 const cases=examples[suite].filter((e:any)=>mode==='all'||(e.results[id].current.reply!==e.case.target||e.results[id].current.stop!=='eos'))
 const active=cases[pos]
 function open(j:any,r?:any){
    reset();units(true);setTrial(j);model(j.plan.source.startsWith('reader-')?'context-631':j.plan.source);changeId(j.id);select(0)
    if(r)example({lines:r.evidence,ask:r.question})
    else if(j.plan.kind==='course')example(revSamples[0])
    show('Try it');window.scrollTo(0,0)
 }
 function saved(key:string){changeId(key);show('My writers');window.scrollTo(0,0)}
 function reuse(recipe:any){edit({recipe});show('Train');window.scrollTo(0,0)}
 function switchTab(k:string){
    if(k==='Results'||k==='Inspect failures'){reset();setTrial(null)}
    show(k)
 }
 return <><Head name="Writer lab" sub="Train a local measurement writer and check its answers. Inference runs on CPU.">
 {tab!=='Train'&&tab!=='My writers'&&<select className="historyPick" value={trial?.id||id} aria-label="Writer model" onChange={e=>{
    const j=lessons.jobs.find((j:any)=>j.id===e.target.value)
    if(j){open(j);return}
    reset();setTrial(null);model(e.target.value);select(0)
 }}><optgroup label="Base writers">{Object.keys(stats.results).sort().map(k=><option key={k} value={k}>{k.startsWith('context')?'Record context':'Token only'} · {k.split('-')[1]}</option>)}</optgroup>{tab==='Try it'&&<optgroup label="Included and trained copies">{lessons.jobs.filter((j:any)=>j.state==='complete').map((j:any)=><option key={j.id} value={j.id}>{pretty(j)}</option>)}</optgroup>}</select>}</Head>
 <div className="tabs major writerTabs">{['Try it','Train','My writers','Results','Inspect failures'].map(k=><button className={tab===k?'chosen':''} key={k} onClick={()=>switchTab(k)}>{k}{k==='My writers'&&lessons.active&&<i className="runningDot"/>}</button>)}</div>
 <div hidden={tab!=='Train'}><TrainPane s={s} stats={stats} fail={fail} lessons={lessons} job={saved} notify={()=>show('My writers')} template={template} source={id}/></div>
 {tab==='My writers'&&<SavedPane lessons={lessons} keyId={keyId} change={changeId} fail={fail} open={open} repeat={reuse}/>} 
 {tab==='Try it'&&<div className="labgrid"><section><article className="writerInput"><div className="between"><h2>Source notes</h2><Tag v="local"/></div>
 <div className="row presets">{[...samples,...(trial?revSamples:[])].map(a=><button key={a.title} onClick={()=>example(a)}>{a.title}</button>)}</div>
 <Field label="Evidence · one record per line"><textarea rows={5} value={text} onChange={e=>{reset();lines(e.target.value)}}/></Field>
 <Field label="Question"><input value={q} onChange={e=>{reset();ask(e.target.value)}} onKeyDown={e=>{if(e.key==='Enter'&&!busy&&q.trim()&&text.trim())run()}}/></Field>
 <label className="tick"><input type="checkbox" checked={compound} onChange={e=>{reset();units(e.target.checked)}}/>Keep units like m/s² and °C together</label>
 <div className="between"><button disabled={!text.includes('\n')} onClick={()=>{reset();lines(text.split('\n').reverse().join('\n'))}}><RefreshCw/>Reverse order</button>
 <button className="primary" disabled={busy||!text.trim()||!q.trim()} onClick={run}><Play/>{busy?'Writing…':'Generate reply'}</button></div></article>
 <article><h2>Teach a writer</h2><p>Use the current notes as a draft. Supply the correct reply yourself. Saved evaluation questions are reserved for checks.</p>
 <div className="row"><button onClick={()=>{edit({prompt:{lines:text,q},source:trial?.plan.source||id});show('Train')}}><FlaskConical/>Draft from this prompt</button>
 {!trial&&<button disabled={!lessons.jobs.some((v:any)=>v.id==='revision-631')} onClick={()=>open(lessons.jobs.find((v:any)=>v.id==='revision-631'))}>Try revisions <ArrowRight/></button>}</div></article>
 <article><h2>How to challenge it</h2><p>Change one digit, swap the names, or ask about a missing person. Try an unfamiliar unit. Check the sign and every decimal place.</p><p>This model learned one sentence pattern from synthetic readings. It can copy the wrong word, mistake a conflict or ignore a correction. It has no access to the FG3 model, reference notes or a search service.</p></article></section>
 <section><article className="generation"><div className="between"><b>Generated answer</b><small>{trial?pretty(trial):id}</small></div>
 {result?<><div className="answer" data-testid="writer-answer">{result.reply||'∅'}</div>
 <div className="tokens">{result.tokens.map((t:string,i:number)=><span key={i} className={result.appears_in_input[i]?'present':''}>{t}</span>)}</div>
 <p>Green means the token occurs in the evidence. A match alone cannot establish correctness.</p>
 {result.route&&<p>Network used · {result.route}</p>}
 {result.decision_words?.length>0&&<p>Decision words · {result.decision_words.join(' · ')}</p>}
 {result.diagnostics?.map((msg:string)=><div className="writerNotice" key={msg}>{msg}</div>)}<small>{result.stop} · {result.tokens.length} tokens · {result.sha256.slice(0,12)}</small></>:<><div className="answer muted">{busy?'Reading your notes…':'Ready for your first question.'}</div><p>Only the evidence lines are available for copying. The decoder can also generate words from its small vocabulary.</p></>}
 </article>
 {trial?<article><h2>Selected writer</h2><p>{pretty(trial)} · {trial.plan.source} · {trial.step} updates</p><p>{trial.plan.protect?'Eight decision words can switch on the revision network. It can miss negation and unfamiliar terms.':'Every reply uses the fine-tuned writer.'}</p>
 <button onClick={()=>saved(trial.id)}>View training and checks <ArrowRight/></button></article>:<article><h2>Selected model</h2><div className="kv">{Object.entries({'Parameters':num(selected.parameters),'Training rows':num(stats.training_rows),'Updates':stats.steps,'Batch size':stats.batch}).map(([k,v]:any)=><div key={k}><small>{k}</small><b>{v}</b></div>)}</div>
 <button onClick={()=>show('Results')}>See all six models <ArrowRight/></button></article>}</section></div>}
 {tab==='Results'&&<><article><div className="between"><h2>Whole pairs by seed</h2><select className="historyPick" aria-label="Writer test set" value={test} onChange={e=>change(e.target.value)}>{Object.entries({final:'Fresh wording',stress:'Mixed stress test',stress_original:'Mixed · original tokens',units:'Compound units',units_original:'Units · original tokens',challenge:'Distractor and new unit',transfer:'Mixed phrasing',dev:'Development'}).map(([k,t])=><option key={k} value={k}>{t}</option>)}</select></div>
 <p>Base writers only. See My writers for the revision models and your training runs. Both answers must match exactly and stop naturally. The same cases repeat across seeds. The record context model also sees which lines share capitalized words with the question and how many lines match.</p>
 {Object.entries(stats.results).sort().map(([name,r]:any)=>{let t=r.scores[test];return <button key={name} className={'scorebar '+(id===name?'active':'')} onClick={()=>{reset();model(name);select(0)}}><span>{name}</span><span className="track"><i style={{width:100*t.pairs/t.total+'%'}}/></span><b>{t.pairs} / {t.total}</b></button>})}
 <small>Choose a row for details. These are specialist results from synthetic measurement prompts.</small></article>
 <div className="stats three"><Tile label="Exact replies" icon={Check} value={scores.exact+' / '+scores.all} sub={id}/><Tile label="Complete pairs" icon={Layers3} value={scores.pairs+' / '+scores.total} sub={test}/><Tile label="Correctly withheld" icon={ShieldCheck} value={scores.withheld+' / '+scores.holds} sub="Absent or conflicting"/></div>
 <article><div className="between"><h2>Generalization checks</h2><button onClick={()=>show('Inspect failures')}>Inspect examples <ArrowRight/></button></div>
 <p>On the mixed stress test, {id} solved {selected.scores.stress_original.pairs} of 16 pairs with the original tokenizer and {selected.scores.stress.pairs} when compound units stayed together. These cases also test similar names, multi-part names, corrections and duplicate reports.</p>
 <p>On the fresh test, {id} solved {stats.crosscheck[id].earlier.pairs} pairs with unrestricted copying and {stats.crosscheck[id].new.pairs} with evidence-only copying. Both versions could read the question.</p>
 <button onClick={()=>download('writer-experiment.json',stats)}><Download/>Export results</button></article></>}
 {tab==='Inspect failures'&&<article><div className="between"><h2>Examples · {id}</h2><select aria-label="Example set" className="historyPick" value={suite} onChange={e=>{scope(e.target.value);select(0)}}><option value="final">Fresh wording</option><option value="stress">Mixed stress test</option><option value="units">Compound units</option></select><select className="historyPick" aria-label="Writer example filter" value={mode} onChange={e=>{view(e.target.value);select(0)}}><option value="all">All examples</option><option value="errors">Mistakes only</option></select></div>
 {active?<><div className="between"><div className="row"><button aria-label="Previous example" disabled={!pos} onClick={()=>select(pos-1)}><ArrowLeft/></button><span>{pos+1} of {cases.length}</span><button aria-label="Next example" disabled={pos+1>=cases.length} onClick={()=>select(pos+1)}><ArrowRight/></button></div><Tag v={active.case.skill}/></div>
 <pre>{active.case.evidence.join('\n')}</pre><h3>{active.case.question}</h3><p>Expected · {active.case.target}</p><div className="pair">
 {['prior','current'].map(k=><div key={k} className="replybox"><small>{suite==='final'?(k==='prior'?'Unrestricted copy':'Evidence only'):(k==='prior'?'Original tokens':'Compound units')}</small><div>{active.results[id][k].reply||'∅'}</div></div>)}</div>
 <button className="primary" onClick={()=>{example({lines:active.case.evidence,ask:active.case.question});units(true);show('Try it')}}>Try this question <ArrowRight/></button></>:<p>No misses in this set. Other seeds and prompts can still fail.</p>}</article>}
 </>
}
